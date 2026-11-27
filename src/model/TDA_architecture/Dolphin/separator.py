import torch
from torch import nn
from torch.nn import functional as F

from .gla import (
    CoarseSelfAttention,
    ConvFFN,
    GLABlock,
    GlobalAttentionBlock,
    HeatDiffusionAttention,
    LocalAttentionBlock,
    dct_1d,
    idct_1d,
)
from .stages import _DecoderStage, _EncoderStage, _SeparatorTDABlock
from .utils import _run_dec_stage, _run_enc_stage


def _resolve_stage_hda_mode(hda_mode: str, is_finest: bool) -> str:
    if hda_mode == "local" or (hda_mode == "finest_local" and is_finest):
        return "local"
    return "dct"


class DolphinSeparator(nn.Module):
    """Multi-scale GLA separator: `depth` encoder stages, a global block, `depth` decoder stages."""

    def __init__(
        self,
        hid_chan: int = 128,
        out_chan: int = 256,
        depth: int = 4,
        enc_gla_blocks: int = 2,
        dec_gla_blocks: int = 3,
        heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.0,
        checkpoint_blocks: bool = False,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        assert depth >= 1, "depth must be >= 1"
        assert enc_gla_blocks >= 1 and dec_gla_blocks >= 1, (
            "enc_gla_blocks and dec_gla_blocks must be >= 1"
        )
        assert hda_mode in ("dct", "local", "finest_local"), (
            f"unsupported hda_mode={hda_mode!r}"
        )

        self.hid_chan = hid_chan
        self.out_chan = out_chan
        self.depth = depth
        self.checkpoint_blocks = checkpoint_blocks
        self.hda_mode = hda_mode
        self.hda_local_kernel = hda_local_kernel

        self.encoder_stages = nn.ModuleList(
            [
                _EncoderStage(
                    channels=hid_chan,
                    num_gla=enc_gla_blocks,
                    heads=heads,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    hda_mode=_resolve_stage_hda_mode(hda_mode, is_finest=(idx == 0)),
                    hda_local_kernel=hda_local_kernel,
                )
                for idx in range(depth)
            ]
        )

        self.top_ga = GlobalAttentionBlock(
            channels=hid_chan,
            heads=heads,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.scale_tdas = nn.ModuleList(
            [
                _SeparatorTDABlock(
                    channels=hid_chan,
                    kernel_size=kernel_size,
                    project_lateral=False,
                )
                for _ in range(depth)
            ]
        )

        self.decoder_stages = nn.ModuleList(
            [
                _DecoderStage(
                    channels=hid_chan,
                    num_gla=dec_gla_blocks,
                    heads=heads,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    hda_mode=_resolve_stage_hda_mode(
                        hda_mode, is_finest=(idx == depth - 1)
                    ),
                    hda_local_kernel=hda_local_kernel,
                )
                for idx in range(depth)
            ]
        )

        self.out_head = nn.Sequential(
            nn.Conv1d(hid_chan, 2 * out_chan, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(out_chan, out_chan, kernel_size=1),
        )

        self.aux_head = nn.Sequential(
            nn.Conv1d(hid_chan, out_chan, kernel_size=1),
            nn.ReLU(),
        )

    def compile_blocks(self, **kwargs):
        limit_attr = (
            "recompile_limit"
            if hasattr(torch._dynamo.config, "recompile_limit")
            else "cache_size_limit"
        )
        setattr(
            torch._dynamo.config,
            limit_attr,
            max(getattr(torch._dynamo.config, limit_attr), 32),
        )
        if not self.checkpoint_blocks:
            for stage in self.encoder_stages:
                for block in stage.gla_blocks:
                    block.compile(**kwargs)
                stage.downsample.compile(**kwargs)
            for stage in self.decoder_stages:
                stage.tda.compile(**kwargs)
                for block in stage.gla_blocks:
                    block.compile(**kwargs)
        self.top_ga.compile(**kwargs)
        for tda in self.scale_tdas:
            tda.compile(**kwargs)
        self.out_head.compile(**kwargs)
        return self

    def _aggregate_scales(
        self, enc_features: list[torch.Tensor], coarse_length: int
    ) -> torch.Tensor:
        coarsest_len = enc_features[-1].shape[-1]
        g_feat = enc_features[-1]
        for feat in enc_features[:-1]:
            if feat.shape[-1] != coarsest_len:
                feat = F.adaptive_avg_pool1d(feat.contiguous(), coarsest_len)
            g_feat = g_feat + feat
        return self.top_ga(g_feat, coarse_length)

    def forward(
        self,
        fused: torch.Tensor,
        audio_x: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:

        assert fused.ndim == 3 and fused.shape[1] == self.hid_chan, (
            f"expected fused of shape (B, {self.hid_chan}, T_a), "
            f"got {tuple(fused.shape)}"
        )

        use_ckpt = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        base_length = fused.shape[-1]
        coarse_length = max(1, base_length // (2**self.depth))

        target_lengths: list[int] = []
        enc_features: list[torch.Tensor] = []
        cur = fused
        for stage in self.encoder_stages:
            target_lengths.append(cur.shape[-1])
            cur = _run_enc_stage(stage, cur, coarse_length, use_ckpt)
            enc_features.append(cur)

        g_bar = self._aggregate_scales(enc_features, coarse_length)
        modulated = [
            tda(feat, g_bar) for tda, feat in zip(self.scale_tdas, enc_features)
        ]

        d_top_aux: torch.Tensor | None = None
        top_down = g_bar
        for idx, (stage, lateral, out_len) in enumerate(
            zip(self.decoder_stages, reversed(modulated), reversed(target_lengths))
        ):
            top_down = _run_dec_stage(
                stage, lateral, top_down, out_len, coarse_length, use_ckpt
            )
            if idx == 0:
                d_top_aux = top_down

        main_out = self.out_head(top_down)

        aux_out: torch.Tensor | None = None
        if return_aux:
            assert audio_x is not None, (
                "audio_x must be provided when return_aux=True for D_3 frequency loss"
            )
            assert d_top_aux is not None
            d3_up = (
                F.interpolate(d_top_aux, size=base_length, mode="nearest")
                if d_top_aux.shape[-1] != base_length
                else d_top_aux
            )
            aux_out = self.aux_head(d3_up) * audio_x

        return main_out, aux_out


__all__ = [
    "CoarseSelfAttention",
    "ConvFFN",
    "DolphinSeparator",
    "GLABlock",
    "GlobalAttentionBlock",
    "HeatDiffusionAttention",
    "LocalAttentionBlock",
    "dct_1d",
    "idct_1d",
]
