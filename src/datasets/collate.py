import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

AUDIO_KEYS = ("mix", "s1", "s2")


def _pad_stack(tensors, dim, max_len=None):
    """Zero-pad tensors along `dim` (negative) to `max_len` (default: longest) and stack."""
    tensors = [torch.as_tensor(t) for t in tensors]
    max_len = max_len or max(t.shape[dim] for t in tensors)
    padded = []
    for t in tensors:
        pad = [0, 0] * (-dim - 1) + [0, max_len - t.shape[dim]]
        padded.append(F.pad(t, pad))
    return torch.stack(padded)


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Items of different length are zero-padded along time; if mix lengths
    differ, the original ones are stored in ``audio_length``.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """
    shapes = {
        key: {tuple(item[key].shape) for item in dataset_items}
        for key in ("mix", "s1", "s2", "video")
        if key in dataset_items[0]
    }
    if all(len(s) == 1 for s in shapes.values()):
        return default_collate(dataset_items)

    audio_len = max(
        item[key].shape[-1] for item in dataset_items for key in AUDIO_KEYS if key in item
    )
    result_batch = {}
    for key in dataset_items[0]:
        values = [item[key] for item in dataset_items]
        if key in AUDIO_KEYS:
            result_batch[key] = _pad_stack(values, dim=-1, max_len=audio_len)
        elif key == "video":
            # mouth crops [..., T, H, W] or embeddings [..., T, D]
            video = torch.as_tensor(values[0])
            is_crop = video.ndim >= 3 and video.shape[-2:] == (96, 96)
            result_batch[key] = _pad_stack(values, dim=-3 if is_crop else -2)
        else:
            result_batch[key] = default_collate(values)

    mix_lengths = [item["mix"].shape[-1] for item in dataset_items]
    if len(set(mix_lengths)) > 1:
        result_batch["audio_length"] = torch.tensor(mix_lengths)
    return result_batch
