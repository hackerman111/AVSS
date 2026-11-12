import itertools
from typing import Callable, List, Optional, Tuple

import torch

EPS = 1e-8


def crop_to_lengths(
    x: torch.Tensor,
    lengths: Optional[torch.Tensor],
) -> List[torch.Tensor]:
    if lengths is None:
        return [x[b] for b in range(x.shape[0])]
    lengths = lengths.long().view(-1).tolist()
    return [x[b, ..., : lengths[b]] for b in range(x.shape[0])]


def si_snr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    estimate = estimate.to(torch.float64)
    target = target.to(torch.float64)
    estimate = estimate - estimate.mean()
    target = target - target.mean()

    scale = (estimate * target).sum() / ((target * target).sum() + eps)
    projection = scale * target
    noise = estimate - projection

    return 10.0 * torch.log10(
        ((projection * projection).sum() + eps) / ((noise * noise).sum() + eps)
    )


def score_matrix(
    estimate: torch.Tensor,
    target: torch.Tensor,
    score_fn: Callable[[torch.Tensor, torch.Tensor], float],
) -> torch.Tensor:
    n_spk = estimate.shape[0]
    matrix = torch.zeros(n_spk, n_spk, dtype=torch.float64)
    for i in range(n_spk):
        for j in range(n_spk):
            matrix[i, j] = float(score_fn(estimate[i], target[j]))
    return matrix


def best_permutation(matrix: torch.Tensor) -> Tuple[int, ...]:
    n_spk = matrix.shape[0]
    return max(
        itertools.permutations(range(n_spk)),
        key=lambda perm: sum(matrix[i, perm[i]] for i in range(n_spk)),
    )


def align_by_si_snr(
    estimate: torch.Tensor,
    target: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    perm = best_permutation(
        score_matrix(estimate, target, lambda e, t: si_snr(e, t, eps))
    )
    order = [0] * len(perm)
    for estimate_index, target_index in enumerate(perm):
        order[target_index] = estimate_index
    return estimate[order]
