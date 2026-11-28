import torch
from torch import nn
from torch.nn import functional as F


class DolphinAudioEncoder(nn.Module):
    """Conv1d encoder: waveform `[B, 1, T]` -> frames `[B, C, T / stride]`."""

    def __init__(
        self,
        out_channels: int = 256,
        kernel_size: int = 16,
        stride: int = 4,
    ):
        super().__init__()
        assert out_channels >= 1, "out_channels must be >= 1"
        assert kernel_size >= stride >= 1, "expected kernel_size >= stride >= 1"
        assert (kernel_size - stride) % 2 == 0, (
            "kernel_size - stride must be even for symmetric padding"
        )

        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = (kernel_size - stride) // 2

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=self.padding,
            bias=False,
        )

    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        if mix.ndim == 2:
            mix = mix.unsqueeze(1)
        if mix.ndim != 3 or mix.shape[1] != 1 or mix.shape[-1] == 0:
            raise ValueError(
                f"expected nonempty mix of shape (B, 1, T) or (B, T), got {tuple(mix.shape)}"
            )

        length = mix.shape[-1]
        min_length = max(length, self.kernel_size)
        pad_right = (min_length - length) + ((-min_length) % self.stride)
        if pad_right > 0:
            mix = F.pad(mix, (0, pad_right))
        return self.conv(mix)


class DolphinAudioDecoder(nn.Module):
    """Transposed-conv decoder, the mirror of `DolphinAudioEncoder`."""

    def __init__(
        self,
        in_channels: int = 256,
        kernel_size: int = 16,
        stride: int = 4,
    ):
        super().__init__()
        assert in_channels >= 1, "in_channels must be >= 1"
        assert kernel_size >= stride >= 1, "expected kernel_size >= stride >= 1"
        assert (kernel_size - stride) % 2 == 0, (
            "kernel_size - stride must be even for symmetric padding"
        )

        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = (kernel_size - stride) // 2

        self.conv = nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=1,
            kernel_size=kernel_size,
            stride=stride,
            padding=self.padding,
            bias=False,
        )

    def forward(self, features: torch.Tensor, n_samples: int) -> torch.Tensor:
        assert features.ndim == 3 and features.shape[1] == self.in_channels, (
            f"expected (B, {self.in_channels}, T_a), got {tuple(features.shape)}"
        )
        assert n_samples >= 1, "n_samples must be >= 1"
        waveform = self.conv(features)
        return waveform[..., :n_samples]
