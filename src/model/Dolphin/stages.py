import torch
from torch import nn
from torch.nn import functional as F

from .avf_module import ChannelLayerNorm
from .gla import GLABlock, _dw_conv1d


class _SeparatorTDABlock(nn.Module):
    """Top-Down Attention (TDA) gate + bias modulation for Dolphin separator."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        project_lateral: bool = False,
    ):
        super().__init__()
        self.rho = nn.Sequential(
            _dw_conv1d(channels, kernel_size=kernel_size),
            ChannelLayerNorm(channels),
            nn.Sigmoid(),
        )
        self.tau = nn.Sequential(
            _dw_conv1d(channels, kernel_size=kernel_size),
            ChannelLayerNorm(channels),
        )
        self.lt_proj = (
            nn.Sequential(
                _dw_conv1d(channels, kernel_size=kernel_size),
                ChannelLayerNorm(channels),
            )
            if project_lateral
            else nn.Identity()
        )

    def forward(
        self,
        lateral: torch.Tensor,
        top_down: torch.Tensor,
        target_length: int | None = None,
    ) -> torch.Tensor:
        out_len = lateral.shape[-1] if target_length is None else target_length
        gate = self.rho(top_down)
        bias = self.tau(top_down)
        lat = self.lt_proj(lateral)

        if lat.shape[-1] != out_len:
            lat = F.interpolate(lat, size=out_len, mode="nearest")
        if gate.shape[-1] != out_len:
            gate = F.interpolate(gate, size=out_len, mode="nearest")
            bias = F.interpolate(bias, size=out_len, mode="nearest")
        return gate * lat + bias


class _EncoderStage(nn.Module):
    """One separator encoder stage: `num_gla` GLA blocks + 2x temporal downsampling."""

    def __init__(
        self,
        channels: int,
        num_gla: int = 2,
        heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.0,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        self.gla_blocks = nn.ModuleList(
            [
                GLABlock(
                    channels,
                    heads=heads,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    hda_mode=hda_mode,
                    hda_local_kernel=hda_local_kernel,
                )
                for _ in range(num_gla)
            ]
        )
        self.downsample = nn.Sequential(
            _dw_conv1d(channels, kernel_size=kernel_size, stride=2),
            ChannelLayerNorm(channels),
        )

    def forward(self, x: torch.Tensor, coarse_length: int) -> torch.Tensor:
        for block in self.gla_blocks:
            x = block(x, coarse_length)
        return self.downsample(x)


class _DecoderStage(nn.Module):
    """One separator decoder stage: TDA fusion + `num_gla` GLA blocks."""

    def __init__(
        self,
        channels: int,
        num_gla: int = 3,
        heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.0,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        self.tda = _SeparatorTDABlock(
            channels, kernel_size=kernel_size, project_lateral=True
        )
        self.gla_blocks = nn.ModuleList(
            [
                GLABlock(
                    channels,
                    heads=heads,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    hda_mode=hda_mode,
                    hda_local_kernel=hda_local_kernel,
                )
                for _ in range(num_gla)
            ]
        )

    def forward(
        self,
        lateral: torch.Tensor,
        top_down: torch.Tensor,
        target_length: int,
        coarse_length: int,
    ) -> torch.Tensor:
        x = self.tda(lateral, top_down, target_length=target_length)
        for block in self.gla_blocks:
            x = block(x, coarse_length)
        return x
