import torch
from torch import nn

from src.model.dprnn.normalization import GlobalLayerNorm


class _PathRNN(nn.Module):
    def __init__(self, feat_dim: int, hidden_size: int):
        super().__init__()
        self.rnn = nn.LSTM(
            feat_dim,
            hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_size * 2, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.fc(output)


class DPRNNBlock(nn.Module):
    def __init__(self, feat_dim: int, hidden_size: int):
        super().__init__()
        self.intra_rnn = _PathRNN(feat_dim, hidden_size)
        self.inter_rnn = _PathRNN(feat_dim, hidden_size)
        self.intra_norm = GlobalLayerNorm(feat_dim)
        self.inter_norm = GlobalLayerNorm(feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 4, f"expected (B, N, K, S), got {tuple(x.shape)}"
        batch, feat, chunk, n_chunks = x.shape

        y = x.permute(0, 3, 2, 1).reshape(batch * n_chunks, chunk, feat)
        y = self.intra_rnn(y)
        y = y.reshape(batch, n_chunks, chunk, feat).permute(0, 3, 2, 1)
        x = x + self.intra_norm(y)

        y = x.permute(0, 2, 3, 1).reshape(batch * chunk, n_chunks, feat)
        y = self.inter_rnn(y)
        y = y.reshape(batch, chunk, n_chunks, feat).permute(0, 3, 1, 2)
        x = x + self.inter_norm(y)

        return x
