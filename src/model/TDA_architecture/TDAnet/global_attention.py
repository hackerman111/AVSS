import math

import torch
from torch import nn
from torch.nn import functional as F

from src.model.dprnn import GlobalLayerNorm


class PositionalEncoding(nn.Module):
    """
    This layer adds sinusoidal position encodings to features of shape
    `[batch, time, channels]`.

    :param channels: number of feature channels, which must be even
    :param max_length: maximum number of time steps
    """

    def __init__(self, channels: int, max_length=10000):
        super().__init__()

        assert channels % 2 == 0, "channels must be even"
        pos = torch.arange(max_length).float().unsqueeze(1)
        ind = torch.arange(0, channels, 2).float()
        ang = pos * torch.exp(-math.log(10000.0) * ind / channels)

        pe = torch.zeros(1, max_length, channels)
        pe[:, :, 0::2] = torch.sin(ang)
        pe[:, :, 1::2] = torch.cos(ang)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        length = x.shape[1]
        assert length <= self.pe.shape[1], "sequence length exceeds max_length"
        return x + self.pe[:, :length].to(dtype=x.dtype)


class TDATransformer(nn.Module):
    """
    This block applies multi-head self-attention with sinusoidal position
    encodings and a convolutional feed-forward network. The feed-forward
    network uses pointwise projections around a depthwise temporal convolution.
    Both stages use global layer normalization and residual connections.

    :param channels: number of input and output channels
    :param heads: number of self-attention heads
    :param dropout: dropout probability
    """

    def __init__(self, channels=64, heads=4, dropout=0.1):
        super().__init__()

        assert heads > 0 and channels % heads == 0, "channels must be divisible by heads"
        self.pos_enc = PositionalEncoding(channels)

        self.attention = nn.MultiheadAttention(
            embed_dim=channels, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm_att = GlobalLayerNorm(channels)
        self.drop_att = nn.Dropout(dropout)

        hid = 2 * channels
        self.ffn = nn.Sequential(
            nn.Conv1d(channels, hid, kernel_size=1, bias=False),
            GlobalLayerNorm(hid),
            nn.Conv1d(
                in_channels=hid,
                out_channels=hid,
                kernel_size=5,
                padding=2,
                groups=hid,
                bias=True,
            ),
            GlobalLayerNorm(hid),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                in_channels=hid, out_channels=channels, kernel_size=1, bias=False
            ),
            GlobalLayerNorm(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        seq = self.pos_enc(x.transpose(1, 2))
        attn_out, _ = self.attention(seq, seq, seq, need_weights=False)
        x = x + self.drop_att(self.norm_att(attn_out.transpose(1, 2)))
        x = x + self.ffn(x)
        return x


class TDAGlobalAttention(nn.Module):
    """
    This module pools all encoder scales to the lowest temporal resolution and
    sums them before the transformer. Its output is upsampled to each scale and
    passed through a sigmoid to gate the corresponding encoder features.

    :param channels: number of channels at each resolution
    :param heads: number of self-attention heads
    :param dropout: dropout probability in the transformer
    """

    def __init__(self, channels=64, heads=4, dropout=0.1):
        super().__init__()

        self.trans = TDATransformer(channels=channels, heads=heads, dropout=dropout)

    def forward(self, features):
        target_length = features[-1].shape[-1]
        pooled = sum(F.adaptive_avg_pool1d(feature, target_length) for feature in features)
        context = self.trans(pooled)
        return tuple(
            F.interpolate(context, size=feature.shape[-1], mode="nearest").sigmoid()
            * feature
            for feature in features
        )
