from torch import nn

from .utils import dw_conv_norm


class DWConv(nn.Module):
    """Stride-2 depthwise conv + norm (halves the time resolution)."""

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(*dw_conv_norm(channels, stride=2))

    def forward(self, x):
        return self.block(x)


class TDAnetEncoder(nn.Module):
    """Returns the input and the output of each downsampling layer."""

    def __init__(self, channels=64, depth=3):
        super().__init__()
        self.layers = nn.ModuleList([DWConv(channels) for _ in range(depth)])

    def forward(self, x):
        out = [x]
        for layer in self.layers:
            x = layer(x)
            out.append(x)
        return tuple(out)
