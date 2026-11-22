from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset


class AVSSDataset(BaseDataset):
    def __init__(self, dataset_dir, part="train", modality="avss", *args, **kwargs):
        if part != "test":
            dataset_dir = Path(dataset_dir)
            s1_dir = dataset_dir / "audio" / part / "s1"
            s2_dir = dataset_dir / "audio" / part / "s2"
            mix_dir = dataset_dir / "audio" / part / "mix"
            video_dir = dataset_dir / "mouths"

            data = []
            for mix_path in sorted(mix_dir.glob("*.wav")):
                s1_path = s1_dir / mix_path.name
                s2_path = s2_dir / mix_path.name

                audio_info = sf.info(str(mix_path))
                if modality != "audio_only":
                    first_speaker_id = mix_path.stem.split("_", maxsplit=1)[0]
                    video_path = video_dir / f"{first_speaker_id}.npz"
                    if not (
                        s1_path.is_file()
                        and s2_path.is_file()
                        and video_path.is_file()
                    ):
                        continue
                    data.append(
                        {
                            "path": str(mix_path.resolve()),
                            "s1": str(s1_path.resolve()),
                            "s2": str(s2_path.resolve()),
                            "mix": str(mix_path.resolve()),
                            "video": str(video_path.resolve()),
                            "audio_len": audio_info.frames / audio_info.samplerate,
                        }
                    )
                else:
                    if not (s1_path.is_file() and s2_path.is_file()):
                        continue
                    data.append(
                        {
                            "path": str(mix_path.resolve()),
                            "s1": str(s1_path.resolve()),
                            "s2": str(s2_path.resolve()),
                            "mix": str(mix_path.resolve()),
                            "audio_len": audio_info.frames / audio_info.samplerate,
                        }
                    )
        else:
            dataset_dir = Path(dataset_dir)
            mix_dir = dataset_dir / "audio" / part / "mix"
            video_dir = dataset_dir / "mouths"

            data = []
            for mix_path in sorted(mix_dir.glob("*.wav")):
                audio_info = sf.info(str(mix_path))
                if modality != "audio_only":
                    first_speaker_id = mix_path.stem.split("_", maxsplit=1)[0]
                    video_path = video_dir / f"{first_speaker_id}.npz"
                    if not (video_path.is_file()):
                        continue
                    data.append(
                        {
                            "path": str(mix_path.resolve()),
                            "mix": str(mix_path.resolve()),
                            "video": str(video_path.resolve()),
                            "audio_len": audio_info.frames / audio_info.samplerate,
                        }
                    )
                else:
                    data.append(
                        {
                            "path": str(mix_path.resolve()),
                            "mix": str(mix_path.resolve()),
                            "audio_len": audio_info.frames / audio_info.samplerate,
                        }
                    )

        super().__init__(data, *args, **kwargs)
