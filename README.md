# Audio-Visual Speech Separation (AVSS)

PyTorch implementation of audio-visual speech separation for the HSE _Deep Learning in Audio_ course. Given a two-speaker mixture and mouth-crop videos of both speakers, the model separates the mixture into two clean utterances.

Supported models:

| Model                                                                                                   | Modality     | Config              |
| ------------------------------------------------------------------------------------------------------- | ------------ | ------------------- |
| **Dolphin** (final): ResNet18 mouth-crop encoder + multi-scale GLA / Heat Diffusion Attention separator | audio-visual | `dolphin_best_fast` |
| TDANet                                                                                                  | audio-only   | `tdanet_l4`         |
| DPRNN                                                                                                   | audio-only   | `baseline`          |

## Contents

- [Installation](#installation)
- [Data format](#data-format)
- [Training](#training)
- [Inference](#inference)
- [Metrics](#metrics)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Credits](#credits)

## Installation

```bash
conda create -n avss python=3.9
conda activate avss
bash install_req.sh
```

`install_req.sh` installs the dependencies (CUDA 12.8 PyTorch builds) and downloads the pretrained visual encoder to `video_encoder_model/resnet18_mstcn_video.pth`. To install only the Python packages: `pip install -r requirements.txt`.

## Data format

Both training/validation data and custom inference data use this layout:

```text
NameOfTheDirectoryWithUtterances
├── audio
│   ├── mix                                  # mixtures: .wav, .flac or .mp3
│   │   └── FirstSpeakerID_SecondSpeakerID.wav
│   ├── s1                                   # ground truth for speaker 1 (optional)
│   │   └── FirstSpeakerID_SecondSpeakerID.wav
│   └── s2                                   # ground truth for speaker 2 (optional)
│       └── FirstSpeakerID_SecondSpeakerID.wav
└── mouths                                   # mouth crops of all speakers
    ├── FirstSpeakerID.npz
    └── SecondSpeakerID.npz
```

Ground truth is only needed to compute metrics. Mouth crops are looked up by the speaker IDs in the mixture name.

## Training

```bash
AVSS_DATASET_DIR=/path/to/dla_dataset python3 train.py -cn=dolphin_best_fast
```

By default the dataset is read from `./dla_dataset`. Any Hydra option can be overridden on the command line, e.g. `dataloader.batch_size=8`. Logging goes to Weights & Biases or Comet ML (see `src/configs/writer`).

## Inference

[`inference.py`](inference.py) applies a model to a dataset and saves the separated utterances. Output file names match the mixture names, so predictions can be paired with the ground truth.

### Custom directory (final model)

Dataset: [`CustomDirDataset`](src/datasets/custom_dir_dataset.py), config [`custom_dir.yaml`](src/configs/datasets/custom_dir.yaml). The path to the data is set with a Hydra option:

```bash
python3 inference.py \
  datasets=custom_dir \
  datasets.test.dataset_dir=/path/to/NameOfTheDirectoryWithUtterances \
  inferencer.from_pretrained=saved/dolphin-best-stride8-local-hda/model_best.pth \
  inferencer.save_path=/path/to/output
```

Result:

```text
/path/to/output
├── s1
│   └── FirstSpeakerID_SecondSpeakerID.wav
└── s2
    └── FirstSpeakerID_SecondSpeakerID.wav
```

If `audio/s1` and `audio/s2` exist in the input directory, metrics are also printed. The data path can alternatively be given through the `AVSS_CUSTOM_DIR` environment variable.

### Other datasets

```bash
# Validation split: metrics + saved audio
python3 inference.py datasets=val_eval \
  datasets.val.dataset_dir=/path/to/dla_dataset \
  +datasets.val.num_videos=2 \
  inferencer.from_pretrained=saved/dolphin-best-stride8-local-hda/model_best.pth \
  inferencer.save_path=/path/to/val_predictions

# Metrics + complexity profiling, no audio saved
python3 inference.py datasets=val_eval \
  datasets.val.dataset_dir=/path/to/dla_dataset \
  +datasets.val.num_videos=2 \
  inferencer.from_pretrained=saved/dolphin-best-stride8-local-hda/model_best.pth \
  inferencer.save_predictions=false \
  inferencer.complexity.enabled=true
```

## Metrics

[`calc_metrics.py`](calc_metrics.py) computes SI-SNRi, SI-SNR, SDRi, SDR, PESQ and STOI from ground-truth and predicted `s1`/`s2` directories. Utterances are matched by file name.

```bash
python3 calc_metrics.py \
  --gt-dir /path/to/NameOfTheDirectoryWithUtterances \
  --pred-dir /path/to/output
```

`--gt-dir` must contain `s1/` and `s2/` (or `audio/s1`, `audio/s2`); `--pred-dir` must contain `s1/` and `s2/`. If `mix/` exists next to the ground truth it is used for SI-SNRi/SDRi, otherwise the mixture is `s1 + s2`. Use `--sample-rate` to change the evaluation sample rate (default 16000).

## Repository structure

```text
train.py, inference.py, calc_metrics.py   entry points
src/configs/                              Hydra configs (models, datasets, metrics, ...)
src/datasets/                             AVSSDataset, CustomDirDataset, collate, dataloaders
src/model/                                Dolphin, TDANet, DPRNN, video encoder
src/loss/, src/metrics/                   losses and metrics
src/trainer/                              Trainer and Inferencer
```

## Credits

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[MIT](LICENSE)
