import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from tqdm.auto import tqdm

from src.model.video_encoder import VideoEncoder

EMBEDS_NPY_NAME = "mouth_embeds.npy"
EMBEDS_INDEX_NAME = "mouth_embeds_index.json"


def _load_mouth(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path) as data:
            return data["data"]
    return np.load(path)


@torch.inference_mode()
def precompute_dataset_video_embeds(
    dataset_dir="dla_dataset",
    checkpoint_path="video_encoder_model/resnet18_mstcn_video.pth",
    batch_size=64,
    device="cuda",
):
    dataset_dir = Path(dataset_dir).resolve()
    mouths_dir = dataset_dir / "mouths"
    files = sorted(f for f in os.listdir(mouths_dir) if f.endswith((".npz", ".npy")))
    if not files:
        raise FileNotFoundError(f"No .npz/.npy files in {mouths_dir}")

    frames = _load_mouth(mouths_dir / files[0]).shape[0]
    encoder = VideoEncoder(str(checkpoint_path)).to(device).eval()

    npy_path = dataset_dir / EMBEDS_NPY_NAME
    idx_path = dataset_dir / EMBEDS_INDEX_NAME
    mmap = open_memmap(
        npy_path, mode="w+", dtype=np.float16, shape=(len(files), frames, 512)
    )
    index = {}

    for start in tqdm(range(0, len(files), batch_size), desc="precompute video embeds"):
        chunk = files[start : start + batch_size]
        crops = np.stack([_load_mouth(mouths_dir / f) for f in chunk], axis=0)
        vid = torch.from_numpy(crops).to(device, non_blocking=True)
        emb = encoder(vid)
        mmap[start : start + len(chunk)] = emb.to(torch.float16).cpu().numpy()
        for offset, fname in enumerate(chunk):
            index[os.path.splitext(fname)[0]] = start + offset

    mmap.flush()
    idx_path.write_text(json.dumps(index))
    return npy_path, idx_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="dla_dataset")
    parser.add_argument(
        "--checkpoint-path", default="video_encoder_model/resnet18_mstcn_video.pth"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    npy_path, idx_path = precompute_dataset_video_embeds(
        dataset_dir=args.dataset_dir,
        checkpoint_path=args.checkpoint_path,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"Saved embeddings to {npy_path} and index to {idx_path}")


if __name__ == "__main__":
    main()
