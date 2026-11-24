from torch import nn
from torch.nn import functional as F

from src.model.dprnn import GlobalLayerNorm


class LocalAttention(nn.Module):
    """
    This layer upsamples the top-down features to match the lateral input.
    Two depthwise convolutions with global layer normalization produce the
    sigmoid gate and the additive term used to modulate the lateral features.

    :param channels: number of channels in both feature maps
    """

    def __init__(self, channels: int):
        super().__init__()

        self.rho = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=5,
                padding=2,
                groups=channels,
                bias=False,
            ),
            GlobalLayerNorm(channels),
            nn.Sigmoid(),
        )

        self.tau = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=5,
                padding=2,
                groups=channels,
                bias=False,
            ),
            GlobalLayerNorm(channels),
        )

    def forward(self, lt, td):
        td = F.interpolate(td, size=lt.shape[-1], mode="nearest")
        rho = self.rho(td)
        tau = self.tau(td)
        return rho * lt + tau


class TDADecoder(nn.Module):
    """
    This decoder starts at the coarsest temporal resolution and applies local
    attention at each finer scale to recover the encoder input resolution.

    :param channels: number of channels at each resolution
    :param depth: number of local attention layers
    """

    def __init__(self, channels=64, depth=3):
        super().__init__()
        self.layers = nn.ModuleList([LocalAttention(channels) for _ in range(depth)])

    def forward(self, features):
        assert len(features) == len(self.layers) + 1, "Unexpected number of feature scales"
        top_down = features[-1]
        for layer, lateral in zip(self.layers, reversed(features[:-1])):
            top_down = layer(lateral, top_down)
        return top_down
