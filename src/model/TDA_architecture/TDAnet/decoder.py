from torch import nn
from torch.nn import functional as F

from .utils import dw_conv_norm


class LocalAttention(nn.Module):
    """Gate and bias from the coarse top-down features modulate the lateral ones."""

    def __init__(self, channels: int):
        super().__init__()
        self.rho = nn.Sequential(*dw_conv_norm(channels), nn.Sigmoid())
        self.tau = nn.Sequential(*dw_conv_norm(channels))
        self.lt_proj = nn.Sequential(*dw_conv_norm(channels))

    def forward(self, lt, td):
        gate = self.rho(td)
        bias = self.tau(td)
        if td.shape[-1] != lt.shape[-1]:
            gate = F.interpolate(gate, size=lt.shape[-1], mode="nearest")
            bias = F.interpolate(bias, size=lt.shape[-1], mode="nearest")
        return gate * self.lt_proj(lt) + bias


class TDADecoder(nn.Module):
    """Goes from the coarsest scale back to the finest with local attention."""

    def __init__(self, channels=64, depth=3):
        super().__init__()
        self.layers = nn.ModuleList([LocalAttention(channels) for _ in range(depth)])

    def forward(self, features):
        top_down = features[-1]
        for layer, lateral in zip(self.layers, reversed(features[:-1])):
            top_down = layer(lateral, top_down)
        return top_down
