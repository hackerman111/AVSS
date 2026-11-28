import torch
from torch import nn
from torch.nn import functional as F

from .avf_module import ChannelLayerNorm
from .utils import _build_heat_kernel_1d, _dct_1d, _freq_sq, _idct_1d


def _dw_conv1d(
    channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    out_channels: int = None,
) -> nn.Conv1d:
    return nn.Conv1d(
        channels,
        channels if out_channels is None else out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        groups=channels,
        bias=False,
    )


def dct_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II along the last dimension."""
    return _dct_1d(x).to(x.dtype)


def idct_1d(x: torch.Tensor) -> torch.Tensor:
    """Inverse of `dct_1d`."""
    return _idct_1d(x).to(x.dtype)


class ConvFFN(nn.Module):
    """Convolutional FFN with GLU gating used inside GA and LA blocks."""

    def __init__(
        self,
        channels: int,
        expand: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden = channels * expand
        self.net = nn.Sequential(
            nn.Conv1d(channels, 2 * hidden, kernel_size=1, bias=False),
            ChannelLayerNorm(2 * hidden),
            _dw_conv1d(2 * hidden, kernel_size=kernel_size),
            nn.GLU(dim=1),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, channels, kernel_size=1, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class CoarseSelfAttention(nn.Module):
    """Coarse-grained Self-Attention (CSA): pool to `coarse_length`, apply SDPA, upsample."""

    def __init__(self, channels: int, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert heads > 0 and channels % heads == 0, (
            "channels must be divisible by heads"
        )
        self.heads = heads
        self.dropout_p = dropout
        self.norm = ChannelLayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)

    def _downsample_and_norm(self, x: torch.Tensor, coarse_length: int) -> torch.Tensor:
        orig_length = x.shape[-1]
        if orig_length <= coarse_length:
            return self.norm.norm(x.transpose(1, 2))

        y = self.norm(x)
        if orig_length % coarse_length == 0:
            ratio = orig_length // coarse_length
            y = F.avg_pool1d(y, kernel_size=ratio, stride=ratio)
        else:
            y = F.adaptive_avg_pool1d(y.contiguous(), coarse_length)
        return y.transpose(1, 2)

    def forward(self, x: torch.Tensor, coarse_length: int) -> torch.Tensor:
        orig_length = x.shape[-1]
        y_t = self._downsample_and_norm(x, coarse_length)

        bsz, seq_len, channels = y_t.shape
        head_dim = channels // self.heads
        qkv = F.linear(y_t, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.view(bsz, seq_len, 3, self.heads, head_dim).unbind(dim=2)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = F.linear(
            attn_out.transpose(1, 2).reshape(bsz, seq_len, channels),
            self.attn.out_proj.weight,
            self.attn.out_proj.bias,
        )
        attn_out = self.drop(attn_out.transpose(1, 2))

        if attn_out.shape[-1] != orig_length:
            attn_out = F.interpolate(attn_out, size=orig_length, mode="nearest")
        return x + attn_out


class GlobalAttentionBlock(nn.Module):
    """Global Attention (GA) block: CSA followed by ConvFFN."""

    def __init__(
        self,
        channels: int,
        heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.csa = CoarseSelfAttention(channels, heads=heads, dropout=dropout)
        self.ffn = ConvFFN(channels, kernel_size=kernel_size, dropout=dropout)

    def forward(self, x: torch.Tensor, coarse_length: int) -> torch.Tensor:
        return self.ffn(self.csa(x, coarse_length))


class HeatDiffusionAttention(nn.Module):
    """Heat diffusion attention, either in the DCT domain or as a local gaussian conv."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        assert hda_mode in ("dct", "local"), f"unsupported hda_mode={hda_mode!r}"
        assert hda_local_kernel >= 3 and hda_local_kernel % 2 == 1, (
            "hda_local_kernel must be an odd integer >= 3"
        )
        self.channels = channels
        self.hda_mode = hda_mode
        self.hda_local_kernel = hda_local_kernel

        self.in_proj = nn.Sequential(
            ChannelLayerNorm(channels),
            _dw_conv1d(channels, kernel_size=kernel_size, out_channels=2 * channels),
        )
        self.raw_diffusion = nn.Parameter(torch.full((1, channels, 1), -1.0))

        self.out_proj = nn.Sequential(
            _dw_conv1d(channels, kernel_size=kernel_size),
            ChannelLayerNorm(channels),
            _dw_conv1d(channels, kernel_size=kernel_size),
            ChannelLayerNorm(channels),
            nn.GELU(),
            _dw_conv1d(channels, kernel_size=kernel_size),
        )

    def _diffusion(self):
        return F.softplus(self.raw_diffusion.float())

    def _diffuse_local(self, x_init: torch.Tensor) -> torch.Tensor:
        weight = _build_heat_kernel_1d(self._diffusion(), self.hda_local_kernel)
        pad = self.hda_local_kernel // 2
        pad_mode = "reflect" if x_init.shape[-1] > pad else "replicate"
        x_pad = F.pad(x_init, (pad, pad), mode=pad_mode)
        return F.conv1d(x_pad, weight.to(x_init.dtype), groups=self.channels)

    def _diffuse_dct(self, x_init: torch.Tensor) -> torch.Tensor:
        freq = dct_1d(x_init).float()
        filt = torch.exp(-self._diffusion() * _freq_sq(x_init.shape[-1], x_init.device))
        return idct_1d(freq * filt).to(x_init.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, t_len = x.shape
        x_init, z_gate = (
            self.in_proj(x).reshape(batch_size, channels, 2, t_len).unbind(dim=2)
        )
        x_hat = (
            self._diffuse_local(x_init)
            if self.hda_mode == "local"
            else self._diffuse_dct(x_init)
        )
        return x + self.out_proj(x_hat * F.silu(z_gate))


class LocalAttentionBlock(nn.Module):
    """Local Attention (LA) block: HDA followed by ConvFFN."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        self.hda = HeatDiffusionAttention(
            channels,
            kernel_size=kernel_size,
            hda_mode=hda_mode,
            hda_local_kernel=hda_local_kernel,
        )
        self.ffn = ConvFFN(channels, kernel_size=kernel_size, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.hda(x))


class GLABlock(nn.Module):
    """Global-Local Attention (GLA) block: sequential GA + LA."""

    def __init__(
        self,
        channels: int,
        heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.0,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        self.ga = GlobalAttentionBlock(
            channels=channels,
            heads=heads,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.la = LocalAttentionBlock(
            channels=channels,
            kernel_size=kernel_size,
            dropout=dropout,
            hda_mode=hda_mode,
            hda_local_kernel=hda_local_kernel,
        )

    def forward(self, x: torch.Tensor, coarse_length: int) -> torch.Tensor:
        return self.la(self.ga(x, coarse_length))
