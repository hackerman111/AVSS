import torch
from torch import nn

from src.model.dprnn.normalization import GlobalLayerNorm

RNN_CLASSES = {"LSTM": nn.LSTM, "GRU": nn.GRU}


class _PathRNN(nn.Module):
    def __init__(self, feat_dim: int, hidden_size: int, rnn_type: str = "LSTM"):
        super().__init__()
        assert (
            rnn_type in RNN_CLASSES
        ), f"rnn_type must be one of {sorted(RNN_CLASSES)}, got {rnn_type!r}"
        self.rnn = RNN_CLASSES[rnn_type](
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
    def __init__(self, feat_dim: int, hidden_size: int, rnn_type: str = "LSTM"):
        super().__init__()
        self.intra_rnn = _PathRNN(feat_dim, hidden_size, rnn_type)
        self.inter_rnn = _PathRNN(feat_dim, hidden_size, rnn_type)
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
