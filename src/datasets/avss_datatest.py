import json
import os
from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset


class AVSSDataset(BaseDataset):
    def __init__(
        self,
        dataset_dir,
        part="train",
        modality="avss",
        video_ext="npz",
        use_manifest_cache=True,
        *args,
        **kwargs,
    ):
        dataset_dir = Path(dataset_dir).resolve()
        need_audio_len = kwargs.get("max_audio_length") is not None
        manifest_path = (
            dataset_dir
            / f".manifest_{part}_{modality}_{video_ext}_{'len' if need_audio_len else 'nolen'}.json"
        )

        if use_manifest_cache and manifest_path.is_file():
            data = json.loads(manifest_path.read_text())
        else:
            mix_dir = dataset_dir / "audio" / part / "mix"
            video_dir = dataset_dir / "mouths"
            video_files = (
                set(os.listdir(video_dir))
                if modality != "audio_only" and video_dir.is_dir()
                else set()
            )
            if part != "test":
                s1_dir = dataset_dir / "audio" / part / "s1"
                s2_dir = dataset_dir / "audio" / part / "s2"
                s1_files = set(os.listdir(s1_dir)) if s1_dir.is_dir() else set()
                s2_files = set(os.listdir(s2_dir)) if s2_dir.is_dir() else set()

            data = []
            for name in sorted(os.listdir(mix_dir)):
                if not name.endswith(".wav"):
                    continue
                if part != "test" and (name not in s1_files or name not in s2_files):
                    continue

                mix_path = str(mix_dir / name)
                rec = {"path": mix_path, "mix": mix_path}

                if modality != "audio_only":
                    stem = os.path.splitext(name)[0]
                    first_speaker_id = stem.split("_", maxsplit=1)[0]
                    vid_name = f"{first_speaker_id}.{video_ext}"
                    if vid_name not in video_files:
                        continue
                    rec["video"] = str(video_dir / vid_name)

                if part != "test":
                    rec["s1"] = str(s1_dir / name)
                    rec["s2"] = str(s2_dir / name)

                if need_audio_len:
                    info = sf.info(mix_path)
                    rec["audio_len"] = info.frames / info.samplerate

                data.append(rec)

            if use_manifest_cache:
                manifest_path.write_text(json.dumps(data))

        super().__init__(data, *args, **kwargs)
