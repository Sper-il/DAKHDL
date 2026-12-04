"""Module DEMO — CLI 1 lệnh dự đoán cảm xúc.

Cấu trúc:
  - __main__.py : CLI `python -m src.demo` -> ghi `result.json` + `index.html`

Cách dùng:
```bash
python -m src.demo \\
  --image data/processed/demo/face_01.png \\
  --audio data/processed/demo/voice_01.wav \\
  --face-ckpt models/checkpoints/face/best.pt \\
  --audio-ckpt models/checkpoints/audio/best.pt \\
  --w-face 0.5 --w-audio 0.5
```

Đặc tả chi tiết: docs/demo.md
Kế hoạch triển khai: docs/plan_remaining.md (bước 4)
"""
from __future__ import annotations

__all__ = ["DEMO_MODULE"]


def mo_ta_demo() -> str:
    """Mô tả ngắn giao diện CLI demo — dùng cho `--help` và tài liệu."""
    return ("python -m src.demo --image <face.png> --audio <voice.wav> "
            "--face-ckpt <best.pt> --audio-ckpt <best.pt> "
            "[--w-face 0.5 --w-audio 0.5]")


DEMO_MODULE = mo_ta_demo
