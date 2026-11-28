import torch
from torch import nn

from src.model.dprnn import GlobalLayerNorm

from .audio_encoder import DolphinAudioDecoder, DolphinAudioEncoder
from .avf_module import AVFModule
from .separator import DolphinSeparator
from .utils import _prepare_visual


class Dolphin(nn.Module):
    """
    Dolphin audio-visual speech separation (https://arxiv.org/abs/2509.23610).

    The mixture is encoded once, fused with lip features in the AVF module and
    passed through the multi-scale GLA separator. One waveform is decoded per
    speaker. In training mode the model also returns `aux_predict*` waveforms
    decoded from an intermediate separator stage, which the loss uses for its
    frequency-domain term.

    `video` is `[B, S, T, 512]` lip embeddings (or raw `[B, S, T, 96, 96]`
    crops for `video_encoder`), one stream per speaker. With a single stream and
    `num_speak=2` the second speaker is the mixture minus the first.
    """

    def __init__(
        self,
        video_encoder: nn.Module | None = None,
        encoder_chan: int = 256,
        hid_chan: int = 128,
        v_in_chan: int = 512,
        v_hid_chan: int = 64,
        depth: int = 4,
        enc_gla_blocks: int = 2,
        dec_gla_blocks: int = 3,
        heads: int = 8,
        num_subspaces: int = 4,
        kernel_size: int = 16,
        stride: int = 4,
        sep_kernel_size: int = 3,
        vffn_depth: int = 4,
        vffn_ffn_channels: int = 128,
        dropout: float = 0.0,
        num_speak: int = 2,
        use_aux_head: bool = True,
        checkpoint_blocks: bool = False,
        hda_mode: str = "dct",
        hda_local_kernel: int = 11,
    ):
        super().__init__()
        assert num_speak >= 1, "num_speak must be >= 1"

        self.num_speak = num_speak
        self.encoder_chan = encoder_chan
        self.hid_chan = hid_chan
        self.v_in_chan = v_in_chan
        self.use_aux_head = use_aux_head
        self.checkpoint_blocks = checkpoint_blocks
        self.hda_mode = hda_mode
        self.hda_local_kernel = hda_local_kernel

        self.video_encoder = video_encoder
        self.audio_encoder = DolphinAudioEncoder(
            out_channels=encoder_chan,
            kernel_size=kernel_size,
            stride=stride,
        )
        self.audio_bottleneck = nn.Sequential(
            GlobalLayerNorm(encoder_chan),
            nn.Conv1d(encoder_chan, hid_chan, kernel_size=1),
        )
        self.avf = AVFModule(
            audio_channels=hid_chan,
            visual_in_channels=v_in_chan,
            visual_hid_channels=v_hid_chan,
            num_subspaces=num_subspaces,
            vffn_depth=vffn_depth,
            vffn_kernel_size=sep_kernel_size,
            vffn_heads=heads,
            vffn_ffn_channels=vffn_ffn_channels,
            dropout=dropout,
        )
        self.separator = DolphinSeparator(
            hid_chan=hid_chan,
            out_chan=encoder_chan,
            depth=depth,
            enc_gla_blocks=enc_gla_blocks,
            dec_gla_blocks=dec_gla_blocks,
            heads=heads,
            kernel_size=sep_kernel_size,
            dropout=dropout,
            checkpoint_blocks=checkpoint_blocks,
            hda_mode=hda_mode,
            hda_local_kernel=hda_local_kernel,
        )
        self.audio_decoder = DolphinAudioDecoder(
            in_channels=encoder_chan,
            kernel_size=kernel_size,
            stride=stride,
        )

    def compile_blocks(self, **kwargs):
        self.avf.compile(**kwargs)
        self.separator.compile_blocks(**kwargs)
        return self

    def forward(
        self,
        mix: torch.Tensor,
        video: torch.Tensor,
        return_aux: bool | None = None,
        **batch,
    ) -> dict[str, torch.Tensor]:
        if mix.ndim == 2:
            mix = mix.unsqueeze(1)
        if mix.ndim != 3 or mix.shape[1] != 1 or mix.shape[-1] == 0:
            raise ValueError(
                f"expected nonempty mix of shape (B, 1, T) or (B, T), got {tuple(mix.shape)}"
            )

        batch_size, _, length = mix.shape
        video, n_streams = _prepare_visual(video, batch_size)
        if self.video_encoder is not None:
            video = self.video_encoder(video)

        audio = self.audio_encoder(mix)
        fused = self.avf(self.audio_bottleneck(audio), video)

        if return_aux is None:
            return_aux = self.training
        return_aux = return_aux and self.use_aux_head
        audio_for_aux = audio.repeat_interleave(n_streams, dim=0) if return_aux else None
        main_feat, aux_feat = self.separator(
            fused, audio_x=audio_for_aux, return_aux=return_aux
        )

        waveforms = self.audio_decoder(main_feat, length).reshape(
            batch_size, n_streams, length
        )
        outputs = {}
        if n_streams == 1 and self.num_speak == 2:
            outputs["predict1"] = waveforms[:, 0:1]
            outputs["predict2"] = mix - waveforms[:, 0:1]
        else:
            for i in range(n_streams):
                outputs[f"predict{i + 1}"] = waveforms[:, i : i + 1]

        if aux_feat is not None:
            aux_waves = self.audio_decoder(aux_feat, length).reshape(
                batch_size, n_streams, length
            )
            for i in range(n_streams):
                outputs[f"aux_predict{i + 1}"] = aux_waves[:, i : i + 1]
        return outputs
