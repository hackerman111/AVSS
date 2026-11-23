import math

import torch
from torch import nn
from torch.nn import functional as F


def depthwise_conv(channels: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(channels, channels, 5, stride=stride, padding=2, groups=channels),
        nn.GroupNorm(1, channels, eps=1e-8),
    )


class GlobalAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            channels, num_heads=8, dropout=0.1, batch_first=True
        )
        self.norm = nn.GroupNorm(1, channels, eps=1e-8)
        self.feed_forward = nn.Sequential(
            nn.Conv1d(channels, 2 * channels, 1, bias=False),
            nn.GroupNorm(1, 2 * channels, eps=1e-8),
            depthwise_conv(2 * channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(2 * channels, channels, 1, bias=False),
            nn.GroupNorm(1, channels, eps=1e-8),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, length = x.shape
        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        frequencies = torch.arange(0, channels, 2, device=x.device, dtype=torch.float32)
        frequencies = torch.exp(frequencies * (-math.log(10000) / channels))
        angles = torch.outer(positions, frequencies)
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

        sequence = x.transpose(1, 2)
        query_key = sequence + encoding.to(x.dtype)
        attended, _ = self.attention(query_key, query_key, sequence, need_weights=False)
        x = x + self.norm(attended.transpose(1, 2))
        return x + self.feed_forward(x)


class LocalAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gate = depthwise_conv(channels)
        self.shift = depthwise_conv(channels)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        coarse = F.interpolate(coarse, size=fine.size(-1), mode="nearest")
        return fine * self.gate(coarse).sigmoid() + self.shift(coarse)


class TDANetBlock(nn.Module):
    def __init__(self, channels: int, num_downsamples: int):
        super().__init__()
        self.downsample = nn.ModuleList(
            depthwise_conv(channels, stride=2) for _ in range(num_downsamples)
        )
        self.global_attention = GlobalAttention(channels)
        self.local_attention = nn.ModuleList(
            LocalAttention(channels) for _ in range(num_downsamples)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        levels = [x]
        for downsample in self.downsample:
            levels.append(downsample(levels[-1]))

        pooled = levels[-1]
        for level in levels[:-1]:
            pooled = pooled + F.adaptive_avg_pool1d(level, pooled.size(-1))
        gate = self.global_attention(pooled).sigmoid()
        levels = [
            level * F.interpolate(gate, size=level.size(-1), mode="nearest")
            for level in levels
        ]

        decoded = levels[-1]
        for attention, fine in zip(self.local_attention, reversed(levels[:-1])):
            decoded = attention(fine, decoded)
        return decoded


class TDANetSeparator(nn.Module):
    """TDANet top-down attention (Li et al., ICLR 2023) for AVSSModel masks."""

    def __init__(
        self,
        in_channels: int,
        n_src: int,
        channels: int,
        num_downsamples: int,
        num_blocks: int,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        self.in_channels = in_channels
        self.n_src = n_src
        self.num_blocks = num_blocks
        self.bottleneck = nn.Sequential(
            nn.GroupNorm(1, in_channels, eps=1e-8),
            nn.Conv1d(in_channels, channels, 1),
        )
        self.block = TDANetBlock(channels, num_downsamples)
        self.mask = nn.Sequential(
            nn.PReLU(), nn.Conv1d(channels, n_src * in_channels, 1), nn.ReLU()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, length = features.shape
        mixture = self.bottleneck(features)
        refined = self.block(mixture)
        for _ in range(self.num_blocks - 1):
            refined = self.block(mixture + refined)
        return self.mask(refined).reshape(batch, self.n_src, channels, length)
