from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset


class AVSSDataset(BaseDataset):
    def __init__(self, dataset_dir, split="train", *args, **kwargs):
        dataset_dir = Path(dataset_dir)
        s1_dir = dataset_dir / "audio" / split / "s1"
        s2_dir = dataset_dir / "audio" / split / "s2"
        mix_dir = dataset_dir / "audio" / split / "mix"
        video_dir = dataset_dir / "mouths"

        data = []
        for mix_path in sorted(mix_dir.glob("*.wav")):
            s1_path = s1_dir / mix_path.name
            s2_path = s2_dir / mix_path.name
            video_path = video_dir / f"{mix_path.stem.split('_', maxsplit=1)[0]}.npz"
            if not (s1_path.is_file() and s2_path.is_file() and video_path.is_file()):
                continue

            audio_info = torchaudio.info(str(mix_path))
            data.append(
                {
                    "path": str(mix_path.resolve()),
                    "s1": str(s1_path.resolve()),
                    "s2": str(s2_path.resolve()),
                    "mix": str(mix_path.resolve()),
                    "video": str(video_path.resolve()),
                    "text": "",
                    "audio_len": audio_info.num_frames / audio_info.sample_rate,
                }
            )

        super().__init__(data, *args, **kwargs)
