import torch
from torch import nn
from torch.nn import functional as F

from .utils import _to_bct


class ChannelLayerNorm(nn.Module):
    """Per-frame LayerNorm over the channel dimension for `[batch, channels, time]` tensors."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _VisualScaleModulation(nn.Module):
    """TDANet-style top-down gate and bias modulation with BatchNorm1d and kernel size 3."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.rho = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.Sigmoid(),
        )
        self.tau = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
        )

    def forward(self, feature: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        gate = self.rho(context)
        bias = self.tau(context)
        if context.shape[-1] != feature.shape[-1]:
            gate = F.interpolate(gate, size=feature.shape[-1], mode="nearest")
            bias = F.interpolate(bias, size=feature.shape[-1], mode="nearest")
        return gate * feature + bias


class _VisualLocalAttention(nn.Module):
    """TDANet-style local attention layer with BatchNorm1d for top-down visual decoding."""

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.mod = _VisualScaleModulation(channels, kernel_size=kernel_size)
        self.lt_proj = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
        )

    def forward(self, lateral: torch.Tensor, top_down: torch.Tensor) -> torch.Tensor:
        return self.mod(self.lt_proj(lateral), top_down)


class _VisualGlobalTransformer(nn.Module):
    """Coarse-scale multi-head self-attention + ConvFFN block for the visual TDANet module."""

    def __init__(
        self,
        channels: int,
        heads: int = 8,
        ffn_channels: int = 128,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert heads > 0 and channels % heads == 0, (
            "visual hidden channels must be divisible by heads"
        )
        padding = kernel_size // 2
        self.heads = heads
        self.dropout_p = dropout
        self.norm_att = ChannelLayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.drop_att = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.Conv1d(channels, ffn_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(ffn_channels),
            nn.Conv1d(
                ffn_channels,
                ffn_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=ffn_channels,
                bias=False,
            ),
            nn.BatchNorm1d(ffn_channels),
            nn.PReLU(ffn_channels),
            nn.Dropout(dropout),
            nn.Conv1d(ffn_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm_att.norm(x.transpose(1, 2))
        bsz, seq_len, channels = normed.shape
        head_dim = channels // self.heads
        qkv = F.linear(
            normed, self.attention.in_proj_weight, self.attention.in_proj_bias
        )
        q, k, v = qkv.view(bsz, seq_len, 3, self.heads, head_dim).unbind(dim=2)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = F.linear(
            attn_out.transpose(1, 2).reshape(bsz, seq_len, channels),
            self.attention.out_proj.weight,
            self.attention.out_proj.bias,
        )
        x = x + self.drop_att(attn_out.transpose(1, 2))

        return x + self.ffn(x)


class VisualFeatureFusion(nn.Module):
    """Small TDANet over the lip features, outputs `[B, out_channels, T_v]`."""

    def __init__(
        self,
        in_channels: int = 512,
        hid_channels: int = 64,
        out_channels: int = 128,
        depth: int = 4,
        kernel_size: int = 3,
        heads: int = 8,
        ffn_channels: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert depth >= 1, "depth must be >= 1"
        assert kernel_size >= 1 and kernel_size % 2 == 1, "kernel_size must be odd"

        self.in_channels = in_channels
        self.hid_channels = hid_channels
        self.out_channels = out_channels
        self.depth = depth

        padding = kernel_size // 2
        self.proj_in = nn.Sequential(
            nn.Conv1d(in_channels, hid_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(hid_channels),
            nn.PReLU(hid_channels),
        )
        self.down_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        hid_channels,
                        hid_channels,
                        kernel_size=kernel_size,
                        stride=2,
                        padding=padding,
                        groups=hid_channels,
                        bias=False,
                    ),
                    nn.BatchNorm1d(hid_channels),
                )
                for _ in range(depth)
            ]
        )
        self.global_trans = _VisualGlobalTransformer(
            channels=hid_channels,
            heads=heads,
            ffn_channels=ffn_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.scale_modulations = nn.ModuleList(
            [
                _VisualScaleModulation(hid_channels, kernel_size=kernel_size)
                for _ in range(depth + 1)
            ]
        )
        self.up_layers = nn.ModuleList(
            [
                _VisualLocalAttention(hid_channels, kernel_size=kernel_size)
                for _ in range(depth)
            ]
        )
        self.proj_out = nn.Conv1d(hid_channels, out_channels, kernel_size=1)

    def forward(
        self, visual: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(visual, (tuple, list)):
            assert len(visual) == 2, f"expected (v_r, v_s) pair, got len={len(visual)}"
            v = _to_bct(visual[0], self.in_channels) + _to_bct(
                visual[1], self.in_channels
            )
        else:
            v = _to_bct(visual, self.in_channels)

        x0 = self.proj_in(v)
        scales = [x0]
        cur = x0
        for down in self.down_layers:
            cur = down(cur)
            scales.append(cur)

        target_len = scales[-1].shape[-1]
        pooled = scales[-1]
        for feat in scales[:-1]:
            if feat.shape[-1] != target_len:
                if feat.shape[-1] % target_len == 0:
                    ratio = feat.shape[-1] // target_len
                    feat = F.avg_pool1d(feat, kernel_size=ratio, stride=ratio)
                else:
                    feat = F.adaptive_avg_pool1d(feat.contiguous(), target_len)
            pooled = pooled + feat

        context = self.global_trans(pooled)
        modulated = [
            mod(feat, context) for mod, feat in zip(self.scale_modulations, scales)
        ]

        top_down = modulated[-1]
        for up, lateral in zip(self.up_layers, reversed(modulated[:-1])):
            top_down = up(lateral, top_down)

        return self.proj_out(x0 + top_down)


class AVFModule(nn.Module):
    """Fuses audio with lip features: a video gate (F_1) plus a video attention (F_2)."""

    def __init__(
        self,
        audio_channels: int = 128,
        visual_in_channels: int = 512,
        visual_hid_channels: int = 64,
        num_subspaces: int = 4,
        vffn_depth: int = 4,
        vffn_kernel_size: int = 3,
        vffn_heads: int = 8,
        vffn_ffn_channels: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert num_subspaces >= 1, "num_subspaces must be >= 1"

        self.audio_channels = audio_channels
        self.num_subspaces = num_subspaces

        self.vffn = VisualFeatureFusion(
            in_channels=visual_in_channels,
            hid_channels=visual_hid_channels,
            out_channels=audio_channels,
            depth=vffn_depth,
            kernel_size=vffn_kernel_size,
            heads=vffn_heads,
            ffn_channels=vffn_ffn_channels,
            dropout=dropout,
        )

        self.w1 = nn.Sequential(
            nn.Conv1d(
                audio_channels,
                audio_channels,
                kernel_size=1,
                groups=audio_channels,
                bias=False,
            ),
            ChannelLayerNorm(audio_channels),
            nn.Sigmoid(),
        )
        self.w2 = nn.Sequential(
            nn.Conv1d(
                audio_channels,
                audio_channels,
                kernel_size=1,
                groups=audio_channels,
                bias=False,
            ),
            ChannelLayerNorm(audio_channels),
        )

        self.w3 = nn.Sequential(
            nn.Conv1d(
                audio_channels,
                audio_channels * num_subspaces,
                kernel_size=1,
                groups=audio_channels,
                bias=False,
            ),
            ChannelLayerNorm(audio_channels * num_subspaces),
        )
        self.w4 = nn.Sequential(
            nn.Conv1d(
                audio_channels,
                audio_channels,
                kernel_size=1,
                groups=audio_channels,
                bias=False,
            ),
            ChannelLayerNorm(audio_channels),
        )

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        assert audio.ndim == 3 and audio.shape[1] == self.audio_channels, (
            f"expected audio of shape (B, {self.audio_channels}, T_a), "
            f"got {tuple(audio.shape)}"
        )

        v_tilde = self.vffn(visual)
        batch_size, channels, t_v = v_tilde.shape
        aud_batch, _, t_a = audio.shape
        if batch_size != aud_batch:
            assert batch_size % aud_batch == 0, (
                f"visual batch ({batch_size}) must be a multiple of audio batch ({aud_batch})"
            )
            n_streams = batch_size // aud_batch
        else:
            n_streams = 1

        a2 = self.w2(audio)
        a4 = self.w4(audio)
        if n_streams > 1:
            a2 = a2.repeat_interleave(n_streams, dim=0)
            a4 = a4.repeat_interleave(n_streams, dim=0)

        v_gate = self.w1(v_tilde)
        if t_v != t_a:
            v_gate = F.interpolate(v_gate, size=t_a, mode="nearest")
        f1 = v_gate * a2

        v_hat = self.w3(v_tilde).reshape(batch_size, channels, self.num_subspaces, t_v)
        v_attn = F.softmax(v_hat.mean(dim=2), dim=1)
        if t_v != t_a:
            v_attn = F.interpolate(v_attn, size=t_a, mode="nearest")
        f2 = v_attn * a4

        return f1 + f2
