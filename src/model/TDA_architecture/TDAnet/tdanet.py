from torch import nn
from torch.nn import functional as F

from src.model.dprnn import GlobalLayerNorm

from .decoder import TDADecoder
from .encoder import TDAnetEncoder
from .global_attention import TDAGlobalAttention


class TDABlock(nn.Module):
    """
    This block projects bottleneck features into the encoder, modulates the
    features at each scale with global attention, and reconstructs the finest
    scale with the decoder. A pointwise projection maps the decoder output
    back to the bottleneck channels before the residual addition.

    :param bottleneck_chan: number of input and output channels
    :param hid_chan: number of channels inside the block
    :param depth: number of downsampling and upsampling steps
    :param heads: number of self-attention heads
    :param dropout: dropout probability in the transformer
    """

    def __init__(
        self,
        bottleneck_chan: int,
        hid_chan: int,
        depth: int,
        heads: int,
        dropout: float,
    ):
        super().__init__()
        self.proj_n = nn.Sequential(
            nn.Conv1d(bottleneck_chan, hid_chan, kernel_size=1, bias=False),
            GlobalLayerNorm(hid_chan),
            nn.PReLU(hid_chan),
        )

        self.encoder = TDAnetEncoder(hid_chan, depth)
        self.global_attention = TDAGlobalAttention(hid_chan, heads, dropout)

        self.decoder = TDADecoder(hid_chan, depth)
        self.proj_out = nn.Conv1d(hid_chan, bottleneck_chan, kernel_size=1)

    def forward(self, x):
        feat = self.encoder(self.proj_n(x))
        attn = self.global_attention(feat)
        decoded = self.decoder(attn)

        return x + self.proj_out(decoded)


class TDANet(nn.Module):
    """
    Time-domain speech separation network for batched mono audio.

    The audio encoder projects the mixture into frames, which are normalized
    and mapped to the bottleneck channels. Each repeat after the first adds
    the original bottleneck features to the previous output and applies a
    depthwise pointwise projection before the shared TDA block. The mask head
    estimates one nonnegative mask per source. A shared transposed convolution
    decodes each masked embedding, and the waveforms are trimmed to the input
    length.

    The input is `[batch, 1, time]` or `[batch, time]`. The output is a dict of
    source waveforms with keys such as `predict1` and shape `[batch, 1, time]`.

    :param encoder_chan: number of audio encoder filters
    :param bottle_chan: number of bottleneck channels
    :param hid_chan: number of channels inside the TDA block
    :param num_speak: number of sources to estimate
    :param kern_size: audio encoder and decoder kernel size in samples.
        The stride is one quarter of the kernel size. At 16 kHz, a kernel
        size of 64 gives a 4 ms window and a 1 ms stride.
    :param depth: number of downsampling steps per TDA block
    :param heads: number of self-attention heads
    :param num_rep: number of applications of the shared TDA block
    :param dropout: dropout probability in the transformer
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
        dropout=0.1,
    ):
        super().__init__()
        assert kern_size >= 4 and kern_size % 4 == 0, "kernel_size must be a multiple of 4"
        assert min(num_speak, num_rep, depth) >= 1, (
            "num_speak, num_rep and depth must be >= 1"
        )

        self.num_speak = num_speak
        self.encoder_chan = encoder_chan
        self.num_rep = num_rep
        self.hop = kern_size // 4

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
        )
        self.rec_proj = nn.Sequential(
            nn.Conv1d(bottle_chan, bottle_chan, kernel_size=1, groups=bottle_chan),
            nn.PReLU(),
        )

        self.mask_head = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(bottle_chan, num_speak * encoder_chan, kernel_size=1),
            nn.ReLU(),
        )

        self.audio_dec = nn.ConvTranspose1d(
            encoder_chan, 1, kern_size, self.hop, padding=kern_size // 2, bias=False
        )

    def forward(self, mix, **batch):
        if mix.ndim == 2:
            mix = mix.unsqueeze(1)
        if mix.ndim != 3 or mix.shape[1] != 1 or mix.shape[-1] == 0:
            raise ValueError(
                f"expected nonempty mix of shape (B, 1, T) or (B, T), got {tuple(mix.shape)}"
            )
        batch_size, _, length = mix.shape
        mix = F.pad(mix, (0, (-length) % self.hop))

        embed = self.audio_enc(mix)
        x0 = self.bottleneck(self.norm(embed))
        x = self.tdablock(x0)
        for _ in range(self.num_rep - 1):
            x = self.tdablock(self.rec_proj(x + x0))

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
