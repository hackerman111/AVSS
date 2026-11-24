import itertools
from typing import Optional

import torch

from src.metrics.audio_metrics.base import BaseAudioMetric
from src.metrics.utils import si_snr


def _batched_si_snr(
    estimate_zm: torch.Tensor, target_zm: torch.Tensor, eps: float
) -> torch.Tensor:
    scale = (estimate_zm * target_zm).sum(dim=-1, keepdim=True) / (
        (target_zm * target_zm).sum(dim=-1, keepdim=True) + eps
    )
    projection = scale * target_zm
    noise = estimate_zm - projection
    ratio = ((projection * projection).sum(dim=-1) + eps) / (
        (noise * noise).sum(dim=-1) + eps
    )
    return 10.0 * torch.log10(ratio)


class SISNRMetric(BaseAudioMetric):
    def score_pair(self, estimate: torch.Tensor, target: torch.Tensor) -> float:
        return si_snr(estimate, target, self.eps)

    @torch.no_grad()
    def compute_tensor(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        mix: Optional[torch.Tensor] = None,
        **batch,
    ) -> torch.Tensor:
        if batch.get(self.length_key) is not None:
            val = super().__call__(estimate=estimate, target=target, mix=mix, **batch)
            return torch.tensor(val, device=estimate.device, dtype=torch.float64)

        assert estimate.shape == target.shape, (
            "shape mismatch during metrics calculation: "
            f"{tuple(estimate.shape)} vs {tuple(target.shape)}"
        )
        est = estimate.detach().to(torch.float64)
        tgt = target.detach().to(torch.float64)
        est_zm = est - est.mean(dim=-1, keepdim=True)
        tgt_zm = tgt - tgt.mean(dim=-1, keepdim=True)

        # Pairwise SI-SNR matrix [B, S_est, S_tgt] on device without CPU sync
        pair_scores = _batched_si_snr(
            est_zm.unsqueeze(2), tgt_zm.unsqueeze(1), self.eps
        )
        n_spk = est.shape[1]
        if n_spk == 1:
            best = pair_scores[:, 0, 0]
        elif n_spk == 2:
            diag = 0.5 * (pair_scores[:, 0, 0] + pair_scores[:, 1, 1])
            swap = 0.5 * (pair_scores[:, 0, 1] + pair_scores[:, 1, 0])
            best = torch.maximum(diag, swap)
        else:
            perms = [
                sum(pair_scores[:, i, p[i]] for i in range(n_spk)) / n_spk
                for p in itertools.permutations(range(n_spk))
            ]
            best = torch.stack(perms, dim=0).amax(dim=0)

        if self.improvement:
            assert mix is not None, "mix is required for SI-SNRi"
            m = mix.detach().to(torch.float64)
            if m.ndim == 3:
                assert m.shape[1] == 1, f"mix must be single-channel, got {m.shape}"
            else:
                m = m.unsqueeze(1)
            assert m.shape[-1] == est.shape[-1], (
                "mix and estimate have different number of samples: "
                f"{m.shape[-1]} vs {est.shape[-1]}"
            )
            m_zm = m - m.mean(dim=-1, keepdim=True)
            base = _batched_si_snr(m_zm, tgt_zm, self.eps).mean(dim=-1)
            best = best - base

        return best.mean()

    @torch.no_grad()
    def __call__(
        self,
        estimate: torch.Tensor,
        target: torch.Tensor,
        mix: Optional[torch.Tensor] = None,
        **batch,
    ) -> float:
        return float(
            self.compute_tensor(
                estimate=estimate, target=target, mix=mix, **batch
            ).item()
        )


class SISNRiMetric(SISNRMetric):
    improvement = True
