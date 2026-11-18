import torch
from torch import nn

from src.metrics.utils import si_snr


class SiSNRWrapper(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, s1, s2, predict1, predict2, **batch):
        scores = []
        for i in range(s1.shape[0]):
            direct = si_snr(predict1[i], s1[i]) + si_snr(predict2[i], s2[i])
            swapped = si_snr(predict1[i], s2[i]) + si_snr(predict2[i], s1[i])
            scores.append(torch.maximum(direct, swapped))
        return {"loss": -torch.stack(scores).mean() / 2}
