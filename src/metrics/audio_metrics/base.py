from typing import Optional

import torch

from src.metrics.base_metric import BaseMetric
from src.metrics.utils import EPS, align_by_si_snr, crop_to_lengths


class BaseAudioMetric(BaseMetric):
    improvement = False

    def __init__(
        self,
        name: Optional[str] = None,
        length_key: str = "audio_length",
        eps: float = EPS,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.length_key = length_key
        self.eps = eps

    def score_pair(self, estimate: torch.Tensor, target: torch.Tensor) -> float:
        raise NotImplementedError()

    def score(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.tensor(
            [
                float(self.score_pair(estimate[k], target[k]))
                for k in range(estimate.shape[0])
            ],
            dtype=torch.float64,
        )

    def _lengths(self, batch: dict, estimate: torch.Tensor) -> Optional[torch.Tensor]:
        lengths = batch.get(self.length_key)
        if lengths is None:
            return None
        lengths = torch.as_tensor(lengths).view(-1)
        assert lengths.shape[0] == estimate.shape[0], (
            f"'{self.length_key}' has {lengths.shape[0]} entries, "
            f"but the batch contains {estimate.shape[0]} items"
        )
        assert int(lengths.max()) <= estimate.shape[-1], (
            f"lengths up to {int(lengths.max())} do not fit into "
            f"{estimate.shape[-1]} samples"
        )
        return lengths

    @torch.no_grad()
    def __call__(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        mix: Optional[torch.Tensor] = None,
        **batch,
    ) -> float:
        assert estimate.shape == target.shape, (
            "shape mismatch during metrics calculation: "
            f"{tuple(estimate.shape)} vs {tuple(target.shape)}"
        )

        estimate = estimate.detach().float()
        target = target.detach().float()
        if mix is not None:
            mix = mix.detach().float()
            if mix.dim() == 3:
                assert mix.shape[1] == 1, f"mix must be single-channel, got {mix.shape}"
                mix = mix.squeeze(1)
            assert mix.shape[-1] == estimate.shape[-1], (
                "mix and estimate have different number of samples: "
                f"{mix.shape[-1]} vs {estimate.shape[-1]}"
            )

        lengths = self._lengths(batch, estimate)
        estimates = crop_to_lengths(estimate, lengths)
        targets = crop_to_lengths(target, lengths)
        mixes = crop_to_lengths(mix, lengths) if mix is not None else None

        values = []
        for index, (est, tgt) in enumerate(zip(estimates, targets)):
            value = self.score(align_by_si_snr(est, tgt, self.eps), tgt).mean()
            if self.improvement:
                mix_as_estimate = mixes[index].unsqueeze(0).expand_as(tgt).contiguous()
                value = value - self.score(mix_as_estimate, tgt).mean()
            values.append(value)

        return torch.stack(values).mean().item()
