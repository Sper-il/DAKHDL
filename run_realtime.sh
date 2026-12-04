#!/bin/bash
# Chạy ứng dụng nhận diện cảm xúc thời gian thực (camera + micro).
#
#   ./run_realtime.sh
#   ./run_realtime.sh --face-ckpt results/runs/<ts>/best.pt --audio-ckpt results/runs/<ts>/best.pt
set -e
cd "$(dirname "$0")"
if [ -f ../.venv/bin/activate ]; then
  source ../.venv/bin/activate
fi
python -m src.demo.realtime_app "$@"
