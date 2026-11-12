from typing import Optional

import torch
from pystoi import stoi

from src.metrics.audio_metrics.base import BaseAudioMetric


class STOIMetric(BaseAudioMetric):
    def __init__(
        self,
        name: Optional[str] = None,
        fs: int = 16000,
        extended: bool = False,
        min_samples: int = 6400,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.fs = fs
        self.extended = extended
        self.min_samples = min_samples

    def score_pair(self, estimate: torch.Tensor, target: torch.Tensor) -> float:
        if estimate.shape[-1] < self.min_samples:
            return 0.0
        score = stoi(
            target.cpu().numpy(), estimate.cpu().numpy(), self.fs, self.extended
        )
        return 0.0 if score != score else float(score)
