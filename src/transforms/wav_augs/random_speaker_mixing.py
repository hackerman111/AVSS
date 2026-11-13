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
        sir_db = torch.empty((), device=s1.device).uniform_(
            self.sir_min_db, self.sir_max_db
        )
        s2_scale = torch.sqrt(
            s1.square().sum()
            / ((s2.square().sum() + self.eps) * torch.pow(10.0, sir_db / 10.0))
        )
        return torch.stack((s1, s2 * s2_scale))
