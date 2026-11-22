import torch
from torch import nn

from src.model.dprnn import Decoder, Encoder


class AVSSModel(nn.Module):
    def __init__(
        self,
        separator: nn.Module,
        n_filters: int = 64,
        kernel_size: int = 32,
        n_src: int = 2,
    ):
        super().__init__()
        assert separator.in_channels == n_filters, (
            f"the separator expects {separator.in_channels} encoder channels, "
            f"but the encoder produces {n_filters}"
        )
        assert separator.n_src == n_src, (
            f"the separator outputs {separator.n_src} masks, but the model "
            f"was asked for {n_src} sources"
        )

        self.n_src = n_src
        self.encoder = Encoder(n_filters, kernel_size)
        self.decoder = Decoder(n_filters, kernel_size)
        self.separator = separator

    def forward(self, mix: torch.Tensor, **batch) -> dict:
        if mix.dim() == 2:
            mix = mix.unsqueeze(1)
        assert (
            mix.dim() == 3 and mix.shape[1] == 1
        ), f"expected mix of shape (B, 1, T) or (B, T), got {tuple(mix.shape)}"
        n_samples = mix.shape[-1]

        features = self.encoder(mix)
        masks = self.separator(features)
        masked = features.unsqueeze(1) * masks

        batch_size, n_src, n_filters, n_frames = masked.shape
        waveforms = self.decoder(
            masked.reshape(batch_size * n_src, n_filters, n_frames), n_samples
        )
        waveforms = waveforms.reshape(batch_size, n_src, n_samples)
        return {
            f"predict{index + 1}": waveforms[:, index : index + 1]
            for index in range(n_src)
        }
