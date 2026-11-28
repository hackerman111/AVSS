# Audio-Visual Speech Separation (AVSS)

PyTorch implementation of audio-visual speech separation for the HSE _Deep Learning in Audio_ course. Given a two-speaker mixture and mouth-crop videos of both speakers, the model separates the mixture into two clean utterances.

Supported models:

| Model                                                                                              | Modality     | Config                 |
| -------------------------------------------------------------------------------------------------- | ------------ | ---------------------- |
| **Dolphin**: ResNet18 mouth-crop encoder + multi-scale GLA / Heat Diffusion Attention separator     | audio-visual | `dolphin_k32_s8_local` |
| **DPRNN**                                                                                          | audio-only   | `dprnn`                |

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
conda create -n avss python=3.12
conda activate avss
bash install_req.sh --inference-only
```

`install_req.sh --inference-only` installs the dependencies with the CUDA 12.8 PyTorch build. `inference.py` loads the visual encoder weights from the trained Dolphin checkpoint. To train Dolphin from scratch, run `bash install_req.sh` to also download the pretrained visual encoder to `video_encoder_model/resnet18_mstcn_video.pth`.

## Data format

Custom inference data uses this layout:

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

The training and validation dataset adds the split name below `audio/`. For example, validation mixtures are in `audio/val/mix/`, with references in `audio/val/s1/` and `audio/val/s2/`. Mouth crops stay in `mouths/`.

## Training

```bash
# Dolphin (default)
AVSS_DATASET_DIR=/path/to/dla_dataset python3 train.py

# DPRNN
AVSS_DATASET_DIR=/path/to/dla_dataset python3 train.py -cn=dprnn
```

By default the dataset is read from `./dla_dataset`. Any Hydra option can be overridden on the command line, e.g. `dataloader.batch_size=4`. Dolphin uses W&B in offline mode. DPRNN uses Comet ML.

The default Dolphin config uses 2,000 training mixtures and 500 validation mixtures. For a new run, set `writer.run_name` if the default output directory already exists.

## Inference

[`inference.py`](inference.py) applies a model to a dataset and saves the separated utterances. Output file names match the mixture names, so predictions can be paired with the ground truth.

Run the commands from the repository root. Place the trained Dolphin checkpoint at `saved/dolphin/model_best.pth` or set `inferencer.from_pretrained` to its actual path.

### Custom directory (final model)

Dataset: [`CustomDirDataset`](src/datasets/custom_dir_dataset.py), config [`custom_dir.yaml`](src/configs/datasets/custom_dir.yaml). The path to the data is set with a Hydra option:

```bash
python3 inference.py \
  datasets=custom_dir \
  datasets.test.dataset_dir=/path/to/NameOfTheDirectoryWithUtterances \
  inferencer.from_pretrained=hf://papayka/AVSS/model_best.pth \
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

Add `+datasets.val.limit=3` for a quick check on three mixtures. In environments that restrict multiprocessing, add `dataloader.num_workers=0`.

```bash
# Validation split: metrics + saved audio
python3 inference.py datasets=val_eval \
  datasets.val.dataset_dir=/path/to/dla_dataset \
  +datasets.val.num_videos=2 \
  inferencer.from_pretrained=hf://papayka/AVSS/model_best.pth \
  inferencer.save_path=/path/to/val_predictions

# Metrics + complexity profiling, no audio saved
python3 inference.py datasets=val_eval \
  datasets.val.dataset_dir=/path/to/dla_dataset \
  +datasets.val.num_videos=2 \
  inferencer.from_pretrained=hf://papayka/AVSS/model_best.pth \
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
src/model/                                Dolphin, DPRNN, video encoder
src/loss/, src/metrics/                   losses and metrics
src/trainer/                              Trainer and Inferencer
```

## Credits

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[MIT](LICENSE)
