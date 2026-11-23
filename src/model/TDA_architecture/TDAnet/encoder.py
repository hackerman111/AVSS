import torch
from torch import nn


class GLN(nn.Module):
    def __init__(self, channels, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.beta = nn.Parameter(torch.ones(1, channels, 1))
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x):
        mean = x.mean(dim=(1, 2), keepdims=True)
        var = x.var(dim=(1, 2), keepdims=True, unbiased=False)

        norm_res = (x - mean) / torch.sqrt(var + self.eps) * self.gamma + self.beta

        return norm_res


class DWCovn(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=5,
                stride=2,
                dilation=2,
                padding=2,
                groups=channels,
                bias=False,
            ),
            GLN(channels=channels),
            nn.PReLU(num_parameters=channels),
        )

    def forward(self, x):
        return self.block(x)


class AudioEncoder(nn.Module):
    def __init__(self, channel=64, kernel_size=32):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=channel,
            kernel_size=kernel_size,
            stride=kernel_size // 4,
            bias=False,
        )

    def forward(self, x):
        return self.conv(x.unsqueeze(1))


class TDAnetEncoder(nn.Module):
    def __init__(self, channels=64, depth=3):
        super().__init__()

        self.layers = nn.ModuleList([DWCovn(channels) for _ in range(depth)])

    def forward(self, x):
        out = [x]
        for layer in self.layers:
            x = layer(x)
            out += [x]
        return tuple(out)
