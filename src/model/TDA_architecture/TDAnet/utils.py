from torch import nn

from src.model.dprnn import GlobalLayerNorm


def dw_conv_norm(channels: int, stride: int = 1):
    """Depthwise conv (k=5) + global layer norm, as a list of layers."""
    return [
        nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            stride=stride,
            padding=2,
            groups=channels,
            bias=False,
        ),
        GlobalLayerNorm(channels),
    ]
