import torch
from torch import Tensor, nn


class RandomSNR(nn.Module):
    def __init__(self, snr_min_db=0.0, snr_max_db=20.0, eps=1e-8):
        super().__init__()
        self.snr_min_db = snr_min_db
        self.snr_max_db = snr_max_db
        self.eps = eps

    def __call__(self, data: Tensor) -> Tensor:
        noise = torch.randn_like(data)
        snr_db = torch.empty((), device=data.device).uniform_(
            self.snr_min_db, self.snr_max_db
        )
        noise_scale = torch.sqrt(
            data.square().sum()
            / ((noise.square().sum() + self.eps) * torch.pow(10.0, snr_db / 10.0))
        )
        return data + noise * noise_scale
