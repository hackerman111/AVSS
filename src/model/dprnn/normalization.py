import torch
from torch import nn


class GlobalLayerNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-8):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() >= 3, f"expected at least 3 dims, got {tuple(x.shape)}"
        assert (
            x.shape[1] == self.num_features
        ), f"expected {self.num_features} channels, got {x.shape[1]}"

        dims = tuple(range(1, x.dim()))
        mean = x.mean(dim=dims, keepdim=True)
        var = x.var(dim=dims, keepdim=True, unbiased=False)

        shape = (1, -1) + (1,) * (x.dim() - 2)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(shape) + self.bias.view(shape)

    def extra_repr(self) -> str:
        return f"{self.num_features}, eps={self.eps}"
