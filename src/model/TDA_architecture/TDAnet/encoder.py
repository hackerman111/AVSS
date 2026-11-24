from torch import nn

from src.model.dprnn import GlobalLayerNorm


class DWConv(nn.Module):
    """
    This layer downsamples features in time using a dilated depthwise
    convolution with stride 2, followed by global layer normalization and PReLU.

    :param channels: number of input and output channels
    """

    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=5,
                stride=2,
                dilation=2,
                padding=4,
                groups=channels,
                bias=False,
            ),
            GlobalLayerNorm(channels),
            nn.PReLU(num_parameters=channels),
        )

    def forward(self, x):
        return self.block(x)


class TDAnetEncoder(nn.Module):
    """
    This encoder collects features at successive temporal resolutions.
    It returns the input followed by the output of each downsampling layer.

    :param channels: number of channels at each resolution
    :param depth: number of downsampling layers
    """

    def __init__(self, channels=64, depth=3):
        super().__init__()

        self.layers = nn.ModuleList([DWConv(channels) for _ in range(depth)])

    def forward(self, x):
        out = [x]
        for layer in self.layers:
            x = layer(x)
            out.append(x)
        return tuple(out)
