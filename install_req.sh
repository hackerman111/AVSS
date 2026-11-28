#!/usr/bin/env bash
set -euo pipefail

ENCODER_URL="https://drive.google.com/file/d/1vqMpxZ5LzJjg50HlZdj_QFJGm2gQmDUD/view?usp=sharing"
ENCODER_OUT="video_encoder_model/resnet18_mstcn_video.pth"

pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt gdown

mkdir -p video_encoder_model saved dla_dataset model

if [[ "${1:-}" == "--inference-only" ]]; then
  exit 0
fi

if [[ ! -f "${ENCODER_OUT}" ]]; then
  gdown --fuzzy "${ENCODER_URL}" -O "${ENCODER_OUT}"
else
  echo "Video encoder already exists at ${ENCODER_OUT}, skipping download."
fi
