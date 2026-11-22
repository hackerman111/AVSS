import torch
from torch import nn

from src.metrics.utils import EPS


# Not the src.metrics.utils.si_snr: that one scores a single pair in
# float64, which the metrics need to rate a near-perfect copy. Here the batch
# dimension is kept and the dtype is left alone, so the backward pass stays in float32
def si_snr(
    estimate: torch.Tensor, target: torch.Tensor, eps: float = EPS
) -> torch.Tensor:
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)

    scale = (estimate * target).sum(dim=-1, keepdim=True) / (
        (target * target).sum(dim=-1, keepdim=True) + eps
    )
    projection = scale * target
    noise = estimate - projection

    ratio = ((projection * projection).sum(dim=-1) + eps) / (
        (noise * noise).sum(dim=-1) + eps
    )
    return 10.0 * torch.log10(ratio).flatten()


class SiSNRWrapper(nn.Module):
    def __init__(self, eps: float = EPS):
        super().__init__()
        self.eps = eps

    def forward(self, s1, s2, predict1, predict2, **batch):
        direct = si_snr(predict1, s1, self.eps) + si_snr(predict2, s2, self.eps)
        swapped = si_snr(predict1, s2, self.eps) + si_snr(predict2, s1, self.eps)
        return {"loss": -torch.maximum(direct, swapped).mean() / 2}
