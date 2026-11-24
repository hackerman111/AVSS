from typing import Optional

import torch

from src.metrics.audio_metrics.base import BaseAudioMetric


class SDRMetric(BaseAudioMetric):
    def __init__(
        self,
        name: Optional[str] = None,
        filter_length: int = 512,
        clamp_db: float = 60.0,
        load_diag: float = 1e-5,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        from fast_bss_eval import bss_eval_sources

        self._bss_eval_sources = bss_eval_sources
        self.filter_length = filter_length
        self.clamp_db = clamp_db
        self.load_diag = load_diag

    def score(self, estimate: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        outputs = self._bss_eval_sources(
            target.float(),
            estimate.float(),
            compute_permutation=False,
            filter_length=self.filter_length,
            clamp_db=self.clamp_db,
            load_diag=self.load_diag,
        )
        return outputs[0].to(torch.float64)


class SDRiMetric(SDRMetric):
    improvement = True
