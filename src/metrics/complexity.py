import gc
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

BYTES_IN_MB = 1024**2


def count_parameters(model: nn.Module) -> dict[str, float]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "params_total_m": (trainable + frozen) / 1e6,
        "params_trainable_m": trainable / 1e6,
        "params_frozen_m": frozen / 1e6,
    }


def model_disk_size(
    model: nn.Module,
    checkpoint_path: Optional[str] = None,
) -> dict[str, float]:
    result = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "state_dict.pth"
        torch.save(model.state_dict(), path)
        result["state_dict_size_mb"] = os.path.getsize(path) / BYTES_IN_MB
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        result["checkpoint_size_mb"] = os.path.getsize(checkpoint_path) / BYTES_IN_MB
    return result


def count_macs(model: nn.Module, batch: dict[str, Any]) -> dict[str, float]:
    was_training = model.training
    model.eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(**batch)
    model.train(was_training)
    return {"macs_g": float(counter.get_total_flops()) / 2 / 1e9}


def inference_memory(model: nn.Module, batch: dict[str, Any]) -> dict[str, float]:
    device = _model_device(model)
    if device.type != "cuda":
        return {}

    was_training = model.training
    model.eval()

    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _inference(model, batch)
    torch.cuda.synchronize(device)

    model.train(was_training)
    return {
        "inference_peak_memory_mb": torch.cuda.max_memory_allocated(device)
        / BYTES_IN_MB
    }


def step_time(
    model: nn.Module,
    batch: dict[str, Any],
    n_warmup: int = 10,
    n_iters: int = 50,
) -> dict[str, float]:
    device = _model_device(model)
    was_training = model.training
    model.eval()
    timings = _measure_time(lambda: _inference(model, batch), device, n_warmup, n_iters)
    model.train(was_training)
    return timings


def profile_complexity(
    model: nn.Module,
    batch: dict[str, Any],
    audio_seconds: Optional[float] = None,
    checkpoint_path: Optional[str] = None,
    n_warmup: int = 10,
    n_iters: int = 50,
) -> dict[str, Any]:
    batch_size = _batch_size(batch)
    assert batch_size == 1, (
        f"the complexity metrics are defined for a single mix with its video, "
        f"but the batch holds {batch_size} items: the numbers would not be "
        f"comparable with other solutions"
    )

    device = _model_device(model)
    result: dict[str, Any] = {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        ),
    }
    if audio_seconds:
        result["audio_seconds"] = float(audio_seconds)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            result[f"shape_{key}"] = str(tuple(value.shape))

    result.update(count_parameters(model))
    result.update(model_disk_size(model, checkpoint_path))
    result.update(count_macs(model, batch))
    result.update(inference_memory(model, batch))
    result.update(step_time(model, batch, n_warmup, n_iters))

    if audio_seconds:
        result["macs_g_per_audio_second"] = result["macs_g"] / audio_seconds
        result["inference_rtf"] = (
            result["inference_time_ms_median"] / 1000 / audio_seconds
        )
    return result


def _batch_size(batch: dict[str, Any]) -> int:
    for value in batch.values():
        if isinstance(value, torch.Tensor):
            return value.shape[0]
    raise ValueError("the batch holds no tensor to take the batch size from")


def _model_device(model: nn.Module) -> torch.device:
    for tensor in list(model.parameters()) + list(model.buffers()):
        return tensor.device
    return torch.device("cpu")


def _inference(model: nn.Module, batch: dict[str, Any]) -> None:
    with torch.no_grad():
        model(**batch)


def _measure_time(
    run: Callable[[], None],
    device: torch.device,
    n_warmup: int,
    n_iters: int,
) -> dict[str, float]:
    for _ in range(n_warmup):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    timings = []
    for _ in range(n_iters):
        start = time.perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - start) * 1000)

    values = torch.tensor(timings, dtype=torch.float64)
    return {
        "inference_time_ms_median": values.median().item(),
        "inference_time_ms_std": values.std(unbiased=False).item(),
    }
