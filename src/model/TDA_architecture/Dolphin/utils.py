import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _build_heat_kernel_1d(k_c: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Gaussian heat-diffusion kernel `[C, 1, K]` for diffusion coefficients `k_c`."""
    radius = kernel_size // 2
    offsets = torch.arange(-radius, radius + 1, device=k_c.device, dtype=torch.float32)
    logits = -offsets.square().view(1, 1, -1) / (4.0 * k_c.float().reshape(-1, 1, 1) + 1e-4)
    return F.softmax(logits, dim=-1)


def _freq_sq(n: int, device: torch.device) -> torch.Tensor:
    p = torch.arange(n, device=device, dtype=torch.float32)
    return ((p * math.pi) / n).square().view(1, 1, n)


def _dct_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II along the last dim (via an FFT of the mirrored signal)."""
    n = x.shape[-1]
    x = x.float()
    spec = torch.fft.rfft(torch.cat((x, x.flip(-1)), dim=-1), dim=-1)[..., :n]
    k = torch.arange(n, device=x.device, dtype=torch.float32)
    twiddle = torch.polar(torch.ones_like(k), -math.pi * k / (2 * n))
    out = (spec * twiddle).real / 2 * math.sqrt(2.0 / n)
    return torch.cat((out[..., :1] / math.sqrt(2.0), out[..., 1:]), dim=-1)


def _idct_1d(x: torch.Tensor) -> torch.Tensor:
    """Inverse of `_dct_1d` (orthonormal DCT-III)."""
    n = x.shape[-1]
    x = x.float()
    k = torch.arange(n, device=x.device, dtype=torch.float32)
    scale = torch.full_like(k, math.sqrt(2.0 / n))
    scale[0] = math.sqrt(1.0 / n)
    twiddle = torch.polar(scale, math.pi * k / (2 * n))
    spec = F.pad(x * twiddle, (0, n))
    return (torch.fft.ifft(spec, dim=-1).real * 2 * n)[..., :n]


def _to_bct(tensor: torch.Tensor, in_channels: int) -> torch.Tensor:
    """Make visual features `[B, C, T]`, accepting both `[B, C, T]` and `[B, T, C]`."""
    if tensor.ndim != 3:
        raise ValueError(f"expected 3D visual features, got {tuple(tensor.shape)}")
    if tensor.shape[1] == in_channels:
        return tensor
    if tensor.shape[-1] == in_channels:
        return tensor.transpose(1, 2)
    raise ValueError(
        f"visual feature dim {in_channels} not found in {tuple(tensor.shape)}"
    )


def _prepare_visual(video: torch.Tensor, batch_size: int):
    """
    Flatten the speaker axis into the batch, returns (video, n_speakers).

    Accepted: `[B, T, D]` or `[B, T, 96, 96]` (one speaker),
    `[B, S, T, D]` or `[B, S, T, 96, 96]` (S speakers).
    """
    if video.shape[0] != batch_size:
        raise ValueError(
            f"batch size mismatch: mix {batch_size}, video {video.shape[0]}"
        )
    if video.ndim == 3 or (video.ndim == 4 and video.shape[-2:] == (96, 96)):
        return video, 1
    if video.ndim in (4, 5):
        return video.flatten(0, 1), video.shape[1]
    raise ValueError(f"unsupported video shape {tuple(video.shape)}")


def _run_enc_stage(stage, x, coarse_length, use_checkpoint):
    if use_checkpoint:
        return checkpoint(stage, x, coarse_length, use_reentrant=False)
    return stage(x, coarse_length)


def _run_dec_stage(stage, lateral, top_down, target_length, coarse_length, use_checkpoint):
    if use_checkpoint:
        return checkpoint(
            stage, lateral, top_down, target_length, coarse_length, use_reentrant=False
        )
    return stage(lateral, top_down, target_length, coarse_length)
