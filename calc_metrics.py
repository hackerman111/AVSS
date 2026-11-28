"""Compute separation metrics between ground-truth and predicted s1/s2 utterances.

Usage:
    python3 calc_metrics.py --gt-dir /path/to/gt --pred-dir /path/to/pred

--gt-dir must contain s1/ and s2/ (or audio/s1 and audio/s2); an optional
mix/ next to them is used for the improvement metrics, otherwise mix = s1 + s2.
--pred-dir must contain s1/ and s2/. Files are matched by name (without extension).
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from src.metrics import (
    PESQMetric,
    SDRiMetric,
    SDRMetric,
    SISNRiMetric,
    SISNRMetric,
    STOIMetric,
)

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3"}


def list_audio(directory):
    return {
        p.stem: p
        for p in Path(directory).iterdir()
        if p.suffix.lower() in AUDIO_EXTENSIONS
    }


def load(path, sr):
    try:
        audio, file_sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(audio[:, 0].copy())
    except sf.SoundFileError:
        wav, file_sr = torchaudio.load(str(path))
        wav = wav[0]
    if file_sr != sr:
        wav = torchaudio.functional.resample(wav, file_sr, sr)
    return wav


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    gt_root = args.gt_dir / "audio" if (args.gt_dir / "audio").is_dir() else args.gt_dir
    gt_s1, gt_s2 = list_audio(gt_root / "s1"), list_audio(gt_root / "s2")
    pred_s1, pred_s2 = (
        list_audio(args.pred_dir / "s1"),
        list_audio(args.pred_dir / "s2"),
    )
    mix = list_audio(gt_root / "mix") if (gt_root / "mix").is_dir() else None

    names = sorted(set(gt_s1) & set(gt_s2) & set(pred_s1) & set(pred_s2))
    if not names:
        raise ValueError("No matching utterances between ground truth and predictions")

    sr = args.sample_rate
    metrics = [
        SISNRiMetric(name="SI-SNRi"),
        SISNRMetric(name="SI-SNR"),
        SDRiMetric(name="SDRi"),
        SDRMetric(name="SDR"),
        PESQMetric(name="PESQ", fs=sr),
        STOIMetric(name="STOI", fs=sr),
    ]
    totals = {m.name: 0.0 for m in metrics}

    for name in tqdm(names):
        wavs = [load(d[name], sr) for d in (gt_s1, gt_s2, pred_s1, pred_s2)]
        if mix is not None:
            wavs.append(load(mix[name], sr))
        n = min(w.shape[0] for w in wavs)
        wavs = [w[:n] for w in wavs]
        mix_wav = wavs[4] if mix is not None else wavs[0] + wavs[1]

        target = torch.stack(wavs[:2]).unsqueeze(0)
        estimate = torch.stack(wavs[2:4]).unsqueeze(0)
        for m in metrics:
            totals[m.name] += float(
                m(estimate=estimate, target=target, mix=mix_wav[None, None])
            )

    print(f"Evaluated {len(names)} utterances")
    for metric_name, total in totals.items():
        print(f"    {metric_name:8s}: {total / len(names):.4f}")


if __name__ == "__main__":
    main()
