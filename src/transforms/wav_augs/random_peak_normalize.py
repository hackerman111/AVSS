import torch
from torch import Tensor, nn


class RandomPeakNormalize(nn.Module):
    def __init__(self, peak_min=0.8, peak_max=0.99, eps=1e-8):
        super().__init__()
        self.peak_min = peak_min
        self.peak_max = peak_max
        self.eps = eps

    def __call__(self, data: Tensor) -> Tensor:
        reduce_dims = (0, -2, -1) if data.ndim >= 3 else tuple(range(data.ndim))
        peak = data.abs().amax(dim=reduce_dims, keepdim=True)
        target_peak = torch.empty_like(peak).uniform_(self.peak_min, self.peak_max)
        gain = target_peak / (peak + self.eps)
        return data * gain
