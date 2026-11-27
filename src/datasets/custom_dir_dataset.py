from pathlib import Path

from src.datasets.base_dataset import BaseDataset

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3"}


def _find_speaker_videos(stem, mouths_dir, num_videos):
    """Split '<spk1>_<spk2>' at the underscore where both mouth crops exist."""
    for i, ch in enumerate(stem):
        if ch == "_":
            videos = [mouths_dir / f"{stem[:i]}.npz", mouths_dir / f"{stem[i + 1:]}.npz"]
            if all(v.is_file() for v in videos):
                return [str(v) for v in videos[:num_videos]]
    return None


def _find_audio(directory, stem):
    for ext in AUDIO_EXTENSIONS:
        path = directory / f"{stem}{ext}"
        if path.is_file():
            return str(path)
    return None


class CustomDirDataset(BaseDataset):
    """Directory with audio/mix, optional audio/s1 and audio/s2, and mouths/*.npz."""

    def __init__(self, dataset_dir, modality="avss", num_videos=2, *args, **kwargs):
        root = Path(dataset_dir)
        audio_dir, mouths_dir = root / "audio", root / "mouths"
        use_video = modality != "audio_only"

        index = []
        for mix in sorted((audio_dir / "mix").iterdir()):
            if mix.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            record = {"mix": str(mix)}

            if use_video:
                videos = _find_speaker_videos(mix.stem, mouths_dir, num_videos)
                if videos is None:
                    raise FileNotFoundError(f"No mouth crops for {mix.name} in {mouths_dir}")
                record["video"] = videos[0] if num_videos == 1 else videos

            s1 = _find_audio(audio_dir / "s1", mix.stem)
            s2 = _find_audio(audio_dir / "s2", mix.stem)
            if s1 and s2:
                record["s1"], record["s2"] = s1, s2

            index.append(record)

        super().__init__(index, *args, **kwargs)
