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
        reduce_dims = (-2, -1) if data.ndim >= 2 else (-1,)
        sig_pow = data.square().sum(dim=reduce_dims, keepdim=True)
        noise_pow = noise.square().sum(dim=reduce_dims, keepdim=True)
        snr_db = torch.empty_like(sig_pow).uniform_(self.snr_min_db, self.snr_max_db)
        noise_scale = torch.sqrt(
            sig_pow / ((noise_pow + self.eps) * torch.pow(10.0, snr_db / 10.0))
        )
        return data + noise * noise_scale
