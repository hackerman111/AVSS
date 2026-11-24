import torch
from torch import Tensor, nn


class RandomSpeakerMixing(nn.Module):
    def __init__(self, sir_min_db=-5.0, sir_max_db=5.0, eps=1e-8):
        super().__init__()
        self.sir_min_db = sir_min_db
        self.sir_max_db = sir_max_db
        self.eps = eps

    def __call__(self, data: Tensor) -> Tensor:
        s1, s2 = data.unbind(0)
        keepdim = s1.ndim >= 3
        reduce_dims = (-2, -1) if s1.ndim >= 2 else (-1,)
        sir_shape = s1.shape[:-2] + (1, 1) if keepdim else ()
        sir_db = torch.empty(sir_shape, device=s1.device, dtype=s1.dtype).uniform_(
            self.sir_min_db, self.sir_max_db
        )
        s1_pow = s1.square().sum(dim=reduce_dims, keepdim=keepdim)
        s2_pow = s2.square().sum(dim=reduce_dims, keepdim=keepdim)
        s2_scale = torch.sqrt(
            s1_pow / ((s2_pow + self.eps) * torch.pow(10.0, sir_db / 10.0))
        )
        return torch.stack((s1, s2 * s2_scale))
