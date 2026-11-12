import torch

from src.metrics.audio_metrics.base import BaseAudioMetric
from src.metrics.utils import si_snr


class SISNRMetric(BaseAudioMetric):
    def score_pair(self, estimate: torch.Tensor, target: torch.Tensor) -> float:
        return si_snr(estimate, target, self.eps)


class SISNRiMetric(SISNRMetric):
    improvement = True
