# Audio-Visual Speech Separation

Give Dolphin an audio recording of two people speaking at once and a video crop of each speaker’s mouth. It returns one audio track per speaker. We built this project for the HSE _Deep Learning in Audio_ course.

- **Dolphin** uses audio and mouth crops. It is the default model for training and inference.
- **DPRNN** separates speakers from audio alone and serves as a baseline.

[Training logs (W&B)](https://forge.coreweave.com/wandb/papayka-hse/AVSS/runs/q61cabp9) · [Dolphin weights on Hugging Face](https://huggingface.co/papayka/AVSS)

## Separate a recording

From the repository root, set up a Python 3.12 environment and install the dependencies:

```bash
conda create -n avss python=3.12
conda activate avss
bash install_req.sh --inference-only
```

The script installs the CUDA 12.8 build of PyTorch. The trained Dolphin checkpoint already includes the weights for the visual encoder.

Put your mixtures and mouth crops in a folder like this:

```text
my_recordings/
├── audio/
│   ├── mix/
│   │   └── alice_bob.wav
│   ├── s1/
│   │   └── alice_bob.wav
│   └── s2/
│       └── alice_bob.wav
└── mouths/
    ├── alice.npz
    └── bob.npz
```

The mixture can be WAV, FLAC, or MP3. Use the two speaker IDs in its filename so Dolphin can find their mouth crops. The `s1` and `s2` folders are optional. Include both if you want metrics against clean reference audio.

```bash
python3 inference.py \
  datasets=custom_dir \
  datasets.test.dataset_dir=/path/to/my_recordings \
  inferencer.save_path=/path/to/output
```

The example writes `output/s1/alice_bob.wav` and `output/s2/alice_bob.wav`. By default the script loads `model_best.pth` from Hugging Face. To use a local checkpoint, add `inferencer.from_pretrained=/path/to/model_best.pth` or set `AVSS_CHECKPOINT` to that path. You can also set `AVSS_CUSTOM_DIR` in place of `datasets.test.dataset_dir`.

## Evaluate the model

To run inference on the validation split and save its predictions:

```bash
python3 inference.py datasets=val_eval \
  datasets.val.dataset_dir=/path/to/dla_dataset \
  +datasets.val.num_videos=2 \
  inferencer.save_path=/path/to/val_predictions
```

The validation loader expects `audio/val/mix/`, `audio/val/s1/`, and `audio/val/s2/` under the dataset root. Mouth crops stay in `mouths/`. Add `+datasets.val.limit=3` for a quick check, or `dataloader.num_workers=0` if your environment restricts multiprocessing.

To print metrics and profile model complexity without writing audio, add `inferencer.save_predictions=false inferencer.complexity.enabled=true`.

To score predictions you already saved, run:

```bash
python3 calc_metrics.py \
  --gt-dir /path/to/my_recordings \
  --pred-dir /path/to/output
```

The script matches files by name and reports SI-SNRi, SI-SNR, SDRi, SDR, PESQ, and STOI. References can be under `audio/s1/` and `audio/s2/` or directly under `s1/` and `s2/`. If there is a `mix/` directory next to the references, the script uses its recordings for the improvement metrics. Otherwise it reconstructs each mixture as `s1 + s2`. The default sample rate is 16 kHz. Use `--sample-rate` to change it.

## Train a model

For fresh Dolphin training, run `bash install_req.sh` to also download the pretrained visual encoder. The training dataset uses `audio/train/` and `audio/val/`, each with its own `mix/`, `s1/`, and `s2/` folders.

```bash
# Dolphin
AVSS_DATASET_DIR=/path/to/dla_dataset python3 train.py

# DPRNN
AVSS_DATASET_DIR=/path/to/dla_dataset python3 train.py -cn=dprnn
```

If you leave `AVSS_DATASET_DIR` unset, training looks in `./dla_dataset`. The default Dolphin config, `dolphin_k32_s8_local`, uses 2,000 training mixtures and 500 validation mixtures and writes W&B logs offline. DPRNN uses Comet ML. Set `writer.run_name` to start a new run if the default output directory already exists.

## Project files

- [`src/model/`](src/model/) contains Dolphin, DPRNN, and the visual encoder.
- [`src/configs/`](src/configs/) contains the Hydra configs for training, inference, and datasets.
- [`src/datasets/`](src/datasets/) contains the data loaders.

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template). Released under the [MIT license](LICENSE).
