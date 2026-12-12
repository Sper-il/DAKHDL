#!/usr/bin/env bash
# Chạy ứng dụng nhận diện cảm xúc thời gian thực (camera + micro).
#
#   bash scripts/run_realtime.sh
#   bash scripts/run_realtime.sh --face-ckpt results/runs/<ts>/best.pt --audio-ckpt results/runs/<ts>/best.pt
set -e
# Vào gốc repo (script nằm trong `scripts/`) để `python -m src.*` và đường dẫn tương đối đúng.
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi
python -m src.demo.realtime_app "$@"
