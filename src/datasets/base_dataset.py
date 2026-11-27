import os
import random

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    """Base dataset for audio-visual speech separation.

    Speaker references and video are optional so the same dataset can serve
    labeled training data and inference-only records.
    """

    def __init__(
        self,
        index,
        target_sr=16000,
        limit=None,
        max_audio_length=None,
        shuffle_index=False,
        instance_transforms=None,
        use_spectrogram=False,
        video_embeds_mmap_path=None,
        video_embeds_index=None,
    ):
        self._assert_index_is_valid(index)
        index = self._filter_records_from_dataset(index, max_audio_length)
        if shuffle_index or limit is not None:
            index = self._shuffle_and_limit_index(index, limit, shuffle_index)

        self._index = index
        self.target_sr = target_sr
        self.instance_transforms = instance_transforms
        self.use_spectrogram = use_spectrogram
        self._video_embeds_mmap_path = (
            str(video_embeds_mmap_path) if video_embeds_mmap_path is not None else None
        )
        self._video_embeds_index = video_embeds_index
        self._video_mmap = None

    def _get_video_mmap(self):
        if self._video_mmap is None and self._video_embeds_mmap_path is not None:
            self._video_mmap = np.load(self._video_embeds_mmap_path, mmap_mode="r")
        return self._video_mmap

    def _load_video_item(self, path):
        if self._video_embeds_index is not None:
            stem = os.path.splitext(os.path.basename(path))[0]
            row = self._video_embeds_index.get(stem)
            if row is not None:
                return np.array(self._get_video_mmap()[row], copy=True)
        return self.load_video(path)

    def __getitem__(self, ind):
        record = self._index[ind]
        mix = self.load_audio(record["mix"])
        item = {
            "mix": mix,
            "mix_path": record["mix"],
        }
        if "video" in record:
            video_ref = record["video"]
            if isinstance(video_ref, list):
                item["video"] = self._stack_videos(
                    [self._load_video_item(path) for path in video_ref]
                )
            else:
                item["video"] = self._load_video_item(video_ref)
            item["video_path"] = video_ref

        has_s1 = "s1" in record
        if has_s1:
            item.update(
                {
                    "s1": self.load_audio(record["s1"]),
                    "s2": self.load_audio(record["s2"]),
                    "s1_path": record["s1"],
                    "s2_path": record["s2"],
                }
            )

        if self.instance_transforms is not None:
            for name, transform in self.instance_transforms.items():
                if name == "get_spectrogram":
                    continue
                if name == "speaker_pair":
                    if not has_s1:
                        continue
                    speakers = transform(torch.stack((item["s1"], item["s2"])))
                    item["s1"], item["s2"] = speakers[0], speakers[1]
                    item["mix"] = item["s1"] + item["s2"]
                elif name == "joint_audio":
                    if not has_s1:
                        continue
                    audio = transform(
                        torch.stack((item["s1"], item["s2"], item["mix"]))
                    )
                    item["s1"], item["s2"], item["mix"] = audio[0], audio[1], audio[2]
                elif name in ("s1", "s2", "video") and name not in item:
                    continue
                else:
                    item[name] = transform(item[name])
        if self.use_spectrogram:
            item["spectrogram"] = self.get_spectrogram(item["mix"])
        return item

    def __len__(self):
        return len(self._index)

    def load_audio(self, path):
        try:
            audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
            if audio.ndim == 1:
                audio = torch.from_numpy(audio).unsqueeze(0)
            else:
                audio = torch.from_numpy(audio[:, 0].copy()).unsqueeze(0)
        except sf.SoundFileError:
            audio, sample_rate = torchaudio.load(path)
            audio = audio[:1].float()
        if sample_rate != self.target_sr:
            audio = torchaudio.functional.resample(audio, sample_rate, self.target_sr)
        return audio

    @staticmethod
    def _stack_videos(videos):
        # speakers' mouth crops may differ in frame count; zero-pad to the longest
        max_frames = max(v.shape[0] for v in videos)
        return np.stack(
            [np.pad(v, [(0, max_frames - v.shape[0])] + [(0, 0)] * (v.ndim - 1)) for v in videos]
        )

    @staticmethod
    def load_video(path):
        if path.endswith(".npz"):
            npy_path = path[:-4] + ".npy"
            if os.path.isfile(npy_path):
                return np.load(npy_path)
            with np.load(path) as data:
                key = "data" if "data" in data.files else data.files[0]
                return data[key]
        return np.load(path)

    def get_spectrogram(self, audio):
        if self.instance_transforms is None:
            return None
        transform = self.instance_transforms.get("get_spectrogram")
        return transform(audio) if transform is not None else None

    @staticmethod
    def _filter_records_from_dataset(index, max_audio_length):
        if max_audio_length is None:
            return index
        return [record for record in index if record["audio_len"] < max_audio_length]

    @staticmethod
    def _assert_index_is_valid(index):
        for i, record in enumerate(index):
            if not isinstance(record, dict):
                raise TypeError(f"Dataset record at index {i} must be a dict")
            if "mix" not in record:
                raise ValueError(f"Dataset record at index {i} is missing 'mix'")
            if ("s1" in record) != ("s2" in record):
                raise ValueError(
                    f"Dataset record at index {i} must contain both 's1' and "
                    "'s2', or neither"
                )

    @staticmethod
    def _shuffle_and_limit_index(index, limit, shuffle_index):
        if shuffle_index:
            random.Random(42).shuffle(index)
        if limit is not None:
            index = index[:limit]
        return index
