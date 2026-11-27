from src.model.dprnn import GlobalLayerNorm
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .decoder import TDADecoder
from .encoder import TDAnetEncoder
from .global_attention import TDAGlobalAttention


class TDABlock(nn.Module):
    """Encoder, global attention and decoder with a residual connection."""

    def __init__(
        self,
        bottleneck_chan: int,
        hid_chan: int,
        depth: int,
        heads: int,
        dropout: float,
        trans_layers: int = 1,
    ):
        super().__init__()
        self.proj_n = nn.Sequential(
            nn.Conv1d(bottleneck_chan, hid_chan, kernel_size=1, bias=False),
            GlobalLayerNorm(hid_chan),
            nn.PReLU(hid_chan),
        )

        self.encoder = TDAnetEncoder(hid_chan, depth)
        self.global_attention = TDAGlobalAttention(
            hid_chan,
            heads,
            dropout,
            num_scales=depth + 1,
            trans_layers=trans_layers,
        )

        self.decoder = TDADecoder(hid_chan, depth)
        self.proj_out = nn.Conv1d(hid_chan, bottleneck_chan, kernel_size=1)

    def forward(self, x):
        feat = self.encoder(self.proj_n(x))
        attn = self.global_attention(feat)
        decoded = self.decoder(attn)

        return x + self.proj_out(decoded)


class TDANet(nn.Module):
    """
    TDANet speech separation (https://openreview.net/pdf?id=fzberKYWKsI).

    The same TDA block is applied `num_rep` times. Input is `[B, 1, T]` or
    `[B, T]`, output is `{"predict1": [B, 1, T], ...}`, one per speaker.
    With `checkpoint_blocks` the blocks are recomputed in the backward pass.
    """

    def __init__(
        self,
        encoder_chan,
        bottle_chan,
        hid_chan,
        num_speak,
        kern_size,
        depth=3,
        heads=4,
        num_rep=4,
        trans_layers: int = 1,
        dropout=0.1,
        checkpoint_blocks: bool = False,
    ):
        super().__init__()

        self.num_speak = num_speak
        self.encoder_chan = encoder_chan
        self.num_rep = num_rep
        self.trans_layers = trans_layers
        self.hop = kern_size // 4
        self.checkpoint_blocks = checkpoint_blocks

        self.audio_enc = nn.Conv1d(
            in_channels=1,
            out_channels=encoder_chan,
            kernel_size=kern_size,
            stride=self.hop,
            padding=kern_size // 2,
            bias=False,
        )

        self.norm = GlobalLayerNorm(encoder_chan)
        self.bottleneck = nn.Conv1d(encoder_chan, bottle_chan, kernel_size=1)
        self.tdablock = TDABlock(
            bottleneck_chan=bottle_chan,
            hid_chan=hid_chan,
            depth=depth,
            heads=heads,
            dropout=dropout,
            trans_layers=trans_layers,
        )
        self.rec_proj = nn.Sequential(
            nn.Conv1d(
                bottle_chan,
                bottle_chan,
                kernel_size=1,
                groups=bottle_chan,
                bias=False,
            ),
            GlobalLayerNorm(bottle_chan),
            nn.PReLU(bottle_chan),
        )

        self.mask_head = nn.Sequential(
            nn.PReLU(bottle_chan),
            nn.Conv1d(bottle_chan, num_speak * encoder_chan, kernel_size=1),
            nn.ReLU(),
        )

        self.audio_dec = nn.ConvTranspose1d(
            encoder_chan, 1, kern_size, self.hop, padding=kern_size // 2, bias=False
        )

    def compile_blocks(self, **kwargs):
        self.tdablock.compile(**kwargs)
        self.rec_proj.compile(**kwargs)
        return self

    def forward(self, mix, **batch):
        if mix.ndim == 2:
            mix = mix.unsqueeze(1)
        if mix.ndim != 3 or mix.shape[1] != 1 or mix.shape[-1] == 0:
            raise ValueError(
                f"expected nonempty mix of shape (B, 1, T) or (B, T), got {tuple(mix.shape)}"
            )
        batch_size, _, length = mix.shape
        mix = F.pad(mix, (0, (-length) % self.hop))

        embed = F.relu(self.audio_enc(mix))
        x0 = self.bottleneck(self.norm(embed))
        use_ckpt = self.checkpoint_blocks and self.training
        x = x0
        for i in range(self.num_rep):
            if i > 0:
                x = self.rec_proj(x + x0)
            x = (
                checkpoint(self.tdablock, x, use_reentrant=False)
                if use_ckpt
                else self.tdablock(x)
            )

        masks = self.mask_head(x).reshape(
            batch_size, self.num_speak, self.encoder_chan, -1
        )
        masked = (embed.unsqueeze(1) * masks).flatten(0, 1)
        waveforms = self.audio_dec(masked).reshape(batch_size, self.num_speak, -1)
        waveforms = waveforms[..., :length]
        return {
            f"predict{index + 1}": waveforms[:, index : index + 1]
            for index in range(self.num_speak)
        }
