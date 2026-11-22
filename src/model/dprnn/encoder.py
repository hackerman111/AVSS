import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, n_filters: int = 64, kernel_size: int = 32):
        super().__init__()
        assert kernel_size % 2 == 0, "kernel_size must be even"
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = kernel_size // 2
        self.conv = nn.Conv1d(1, n_filters, kernel_size, stride=self.stride, bias=False)

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        assert (
            mix.dim() == 3 and mix.shape[1] == 1
        ), f"expected (B, 1, T), got {tuple(mix.shape)}"
        rest = (-mix.shape[-1]) % self.stride
        mix = F.pad(mix, (self.stride, self.stride + rest))
        return F.relu(self.conv(mix))


class Decoder(nn.Module):
    def __init__(self, n_filters: int = 64, kernel_size: int = 32):
        super().__init__()
        assert kernel_size % 2 == 0, "kernel_size must be even"
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = kernel_size // 2
        self.conv = nn.ConvTranspose1d(
            n_filters, 1, kernel_size, stride=self.stride, bias=False
        )

    def forward(self, features: torch.Tensor, n_samples: int) -> torch.Tensor:
        assert features.dim() == 3, f"expected (B, N, L'), got {tuple(features.shape)}"
        waveform = self.conv(features)
        return waveform[..., self.stride : self.stride + n_samples]
