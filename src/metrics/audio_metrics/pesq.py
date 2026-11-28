from typing import Optional

import torch

from src.metrics.audio_metrics.base import BaseAudioMetric

MIN_PESQ = {"nb": -0.5, "wb": 1.04}


class PESQMetric(BaseAudioMetric):
    def __init__(
        self,
        name: Optional[str] = None,
        fs: int = 16000,
        min_samples: int = 4000,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        from pesq import BufferTooShortError, NoUtterancesError, PesqError, pesq

        assert fs in (8000, 16000), f"PESQ supports 8 or 16 kHz only, got {fs}"
        self._pesq = pesq
        self._pesq_errors = (NoUtterancesError, BufferTooShortError, PesqError, ValueError)
        self.fs = fs
        self.mode = "nb" if fs == 8000 else "wb"
        self.fallback_score = MIN_PESQ[self.mode]
        self.min_samples = min_samples

    def score_pair(self, estimate: torch.Tensor, target: torch.Tensor) -> float:
        if (
            estimate.shape[-1] < self.min_samples
            or estimate.abs().max() == 0
            or target.abs().max() == 0
        ):
            return self.fallback_score

        try:
            score = float(
                self._pesq(self.fs, target.cpu().numpy(), estimate.cpu().numpy(), self.mode)
            )
        except self._pesq_errors:
            return self.fallback_score
        return self.fallback_score if score != score else score
