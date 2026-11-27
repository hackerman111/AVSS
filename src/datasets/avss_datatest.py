import json
import os
from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset
from src.utils.precompute_video_embeds import EMBEDS_INDEX_NAME, EMBEDS_NPY_NAME


class AVSSDataset(BaseDataset):
    def __init__(
        self,
        dataset_dir,
        part="train",
        modality="avss",
        video_ext="npz",
        num_videos=1,
        use_video_embeds=True,
        *args,
        **kwargs,
    ):
        dataset_dir = Path(dataset_dir).resolve()
        mix_dir = dataset_dir / "audio" / part / "mix"
        s1_dir = dataset_dir / "audio" / part / "s1"
        s2_dir = dataset_dir / "audio" / part / "s2"
        video_dir = dataset_dir / "mouths"
        use_video = modality != "audio_only"
        has_targets = part != "test"
        need_audio_len = kwargs.get("max_audio_length") is not None

        video_files = set(os.listdir(video_dir)) if use_video else set()
        s1_files = set(os.listdir(s1_dir)) if has_targets else set()
        s2_files = set(os.listdir(s2_dir)) if has_targets else set()

        index = []
        for name in sorted(os.listdir(mix_dir)):
            if not name.endswith(".wav"):
                continue
            if has_targets and (name not in s1_files or name not in s2_files):
                continue

            record = {"mix": str(mix_dir / name)}

            if use_video:
                # file names look like "<speaker1>_<speaker2>.wav"
                speakers = name[: -len(".wav")].split("_", maxsplit=1)[:num_videos]
                videos = [f"{speaker}.{video_ext}" for speaker in speakers]
                if len(videos) < num_videos or not all(v in video_files for v in videos):
                    continue
                paths = [str(video_dir / v) for v in videos]
                record["video"] = paths[0] if num_videos == 1 else paths

            if has_targets:
                record["s1"] = str(s1_dir / name)
                record["s2"] = str(s2_dir / name)

            if need_audio_len:
                info = sf.info(record["mix"])
                record["audio_len"] = info.frames / info.samplerate

            index.append(record)

        # optional precomputed lip embeddings (see src/utils/precompute_video_embeds.py)
        embeds_path = dataset_dir / EMBEDS_NPY_NAME
        embeds_index_path = dataset_dir / EMBEDS_INDEX_NAME
        embeds_index = None
        if use_video and use_video_embeds and embeds_path.is_file():
            if embeds_index_path.is_file():
                embeds_index = json.loads(embeds_index_path.read_text())

        super().__init__(
            index,
            *args,
            video_embeds_mmap_path=embeds_path if embeds_index else None,
            video_embeds_index=embeds_index,
            **kwargs,
        )
