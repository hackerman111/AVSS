import torch
from torch import nn

from src.loss.si_snr_loss import si_snr
from src.metrics.utils import EPS


def _stft_mag(wav, n_fft, hop_length):
    spec = torch.stft(
        wav.float().reshape(wav.shape[0], -1),
        n_fft=n_fft,
        hop_length=hop_length,
        window=torch.hann_window(n_fft, device=wav.device),
        return_complex=True,
    )
    return spec.abs().flatten(1)


def _mag_si_snr(est, tgt, eps):
    scale = (est * tgt).sum(-1, keepdim=True) / (
        (tgt * tgt).sum(-1, keepdim=True) + eps
    )
    proj = scale * tgt
    noise = est - proj
    ratio = ((proj**2).sum(-1) + eps) / ((noise**2).sum(-1) + eps)
    return 10 * torch.log10(ratio)


def freq_si_snr(estimate, target, n_fft=512, hop_length=128, eps=EPS):
    """SI-SNR computed on STFT magnitudes (Appendix D of the Dolphin paper)."""
    est = _stft_mag(estimate, n_fft, hop_length)
    tgt = _stft_mag(target, n_fft, hop_length)
    return _mag_si_snr(est, tgt, eps)


class DolphinLoss(nn.Module):
    """
    Time-domain SI-SNR plus a frequency-domain SI-SNR on the auxiliary output:

        L = -((1 - lambda) * SI-SNR_t + lambda * SI-SNR_f)

    lambda starts at `init_lambda`, and after `decay_start_epoch` it is
    multiplied by `decay_factor` every `decay_step` epochs. Once it falls below
    `min_lambda` the frequency term is switched off.

    Speakers are matched by the video, so PIT is off by default.
    """

    def __init__(
        self,
        init_lambda=0.4,
        decay_start_epoch=80,
        decay_step=5,
        decay_factor=0.8,
        min_lambda=0.01,
        n_fft=512,
        hop_length=128,
        pit=False,
        eps=EPS,
    ):
        super().__init__()
        self.init_lambda = init_lambda
        self.decay_start_epoch = decay_start_epoch
        self.decay_step = decay_step
        self.decay_factor = decay_factor
        self.min_lambda = min_lambda
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pit = pit
        self.eps = eps

    def lambda_weight(self, epoch):
        lam = self.init_lambda
        if epoch is not None and epoch > self.decay_start_epoch:
            steps = (epoch - self.decay_start_epoch) // self.decay_step
            lam = lam * self.decay_factor**steps
        return 0.0 if lam < self.min_lambda else lam

    def _score(self, predict, aux_predict, target, lam):
        score = si_snr(predict.float(), target.float(), self.eps)
        if aux_predict is None or lam == 0.0:
            return score
        freq_score = freq_si_snr(
            aux_predict, target, self.n_fft, self.hop_length, self.eps
        )
        return (1 - lam) * score + lam * freq_score

    def forward(
        self,
        s1,
        predict1,
        s2=None,
        predict2=None,
        aux_predict1=None,
        aux_predict2=None,
        epoch=None,
        **batch,
    ):
        lam = self.lambda_weight(epoch)

        if s2 is None or predict2 is None:
            return {"loss": -self._score(predict1, aux_predict1, s1, lam).mean()}

        direct = self._score(predict1, aux_predict1, s1, lam) + self._score(
            predict2, aux_predict2, s2, lam
        )
        if self.pit:
            swapped = self._score(predict1, aux_predict1, s2, lam) + self._score(
                predict2, aux_predict2, s1, lam
            )
            direct = torch.maximum(direct, swapped)
        return {"loss": -direct.mean() / 2}
