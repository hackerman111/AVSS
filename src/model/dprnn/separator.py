from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

from src.model.dprnn.blocks import DPRNNBlock
from src.model.dprnn.normalization import GlobalLayerNorm


class DPRNNSeparator(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        feat_dim: int = 64,
        hidden_size: int = 128,
        n_blocks: int = 6,
        n_src: int = 2,
        chunk_size: int = 100,
        rnn_type: str = "LSTM",
    ):
        super().__init__()
        assert chunk_size % 2 == 0, "chunk_size must be even"

        self.in_channels = in_channels
        self.feat_dim = feat_dim
        self.n_src = n_src
        self.chunk_size = chunk_size
        self.hop_size = chunk_size // 2

        self.norm = GlobalLayerNorm(in_channels)
        self.bottleneck = nn.Conv1d(in_channels, feat_dim, 1)

        self.blocks = nn.ModuleList(
            DPRNNBlock(feat_dim, hidden_size, rnn_type) for _ in range(n_blocks)
        )

        self.prelu = nn.PReLU()
        self.mask_conv = nn.Conv2d(feat_dim, n_src * feat_dim, 1)
        self.out_conv = nn.Conv1d(feat_dim, in_channels, 1)
        self.mask_activation = nn.ReLU()

    def segment(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        batch, feat, length = x.shape
        rest = (-length) % self.hop_size
        x = F.pad(x, (self.hop_size, self.hop_size + rest))

        chunks = F.unfold(
            x.unsqueeze(-1),
            kernel_size=(self.chunk_size, 1),
            stride=(self.hop_size, 1),
        )
        return chunks.reshape(batch, feat, self.chunk_size, -1), rest

    def overlap_add(self, chunks: torch.Tensor, length: int, rest: int) -> torch.Tensor:
        batch, feat, chunk, n_chunks = chunks.shape
        padded_length = length + 2 * self.hop_size + rest

        folded = F.fold(
            chunks.reshape(batch, feat * chunk, n_chunks),
            output_size=(padded_length, 1),
            kernel_size=(self.chunk_size, 1),
            stride=(self.hop_size, 1),
        )
        folded = folded.reshape(batch, feat, padded_length)
        return folded[..., self.hop_size : self.hop_size + length]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        assert features.dim() == 3, f"expected (B, N, L'), got {tuple(features.shape)}"
        batch, _, length = features.shape

        x = self.bottleneck(self.norm(features))

        x, rest = self.segment(x)
        for block in self.blocks:
            x = block(x)

        x = self.mask_conv(self.prelu(x))
        x = x.reshape(batch * self.n_src, self.feat_dim, self.chunk_size, -1)

        x = self.overlap_add(x, length, rest)
        masks = self.mask_activation(self.out_conv(x))
        return masks.reshape(batch, self.n_src, self.in_channels, length)
