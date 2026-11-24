from torch import nn
from torch.nn import functional as F

from src.model.dprnn import GlobalLayerNorm

from .utils import dw_conv_norm


class TDATransformer(nn.Module):
    """Pre-norm self-attention + a conv feed-forward network."""

    def __init__(self, channels=64, heads=4, dropout=0.1):
        super().__init__()

        self.norm_att = GlobalLayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.drop_att = nn.Dropout(dropout)

        hid = 2 * channels
        self.ffn = nn.Sequential(
            GlobalLayerNorm(channels),
            nn.Conv1d(channels, hid, kernel_size=1, bias=False),
            GlobalLayerNorm(hid),
            nn.Conv1d(
                in_channels=hid,
                out_channels=hid,
                kernel_size=5,
                padding=2,
                groups=hid,
                bias=False,
            ),
            GlobalLayerNorm(hid),
            nn.PReLU(hid),
            nn.Dropout(dropout),
            nn.Conv1d(
                in_channels=hid, out_channels=channels, kernel_size=1, bias=False
            ),
            GlobalLayerNorm(channels),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        normed = self.norm_att(x).transpose(1, 2)
        attn_out, _ = self.attention(normed, normed, normed, need_weights=False)
        x = x + self.drop_att(attn_out.transpose(1, 2))
        x = x + self.ffn(x)
        return x


class _ScaleModulation(nn.Module):
    """Gate and bias from the global context modulate one encoder scale."""

    def __init__(self, channels: int):
        super().__init__()
        self.rho = nn.Sequential(*dw_conv_norm(channels), nn.Sigmoid())
        self.tau = nn.Sequential(*dw_conv_norm(channels))

    def forward(self, feature, context):
        gate = self.rho(context)
        bias = self.tau(context)
        if context.shape[-1] != feature.shape[-1]:
            gate = F.interpolate(gate, size=feature.shape[-1], mode="nearest")
            bias = F.interpolate(bias, size=feature.shape[-1], mode="nearest")
        return gate * feature + bias


class TDAGlobalAttention(nn.Module):
    """Pools all scales to the coarsest one, runs a transformer, modulates each scale."""

    def __init__(
        self,
        channels=64,
        heads=4,
        dropout=0.1,
        num_scales=5,
        trans_layers: int = 1,
    ):
        super().__init__()
        self.trans = (
            TDATransformer(channels=channels, heads=heads, dropout=dropout)
            if trans_layers == 1
            else nn.Sequential(
                *[
                    TDATransformer(channels=channels, heads=heads, dropout=dropout)
                    for _ in range(trans_layers)
                ]
            )
        )
        self.scale_modulations = nn.ModuleList(
            [_ScaleModulation(channels) for _ in range(num_scales)]
        )

    def forward(self, features):
        target_length = features[-1].shape[-1]
        pooled = features[-1]
        for feature in features[:-1]:
            if feature.shape[-1] != target_length:
                feature = F.adaptive_avg_pool1d(feature, target_length)
            pooled = pooled + feature
        context = self.trans(pooled)
        return tuple(
            mod(feature, context)
            for mod, feature in zip(self.scale_modulations, features)
        )
