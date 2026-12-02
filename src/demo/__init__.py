"""Module DEMO — dự đoán cảm xúc đa phương tiện (mặt + tiếng).

CLI 1 lệnh:

    python -m src.demo \
      --image data/processed/demo/face_04_label3_happy.png \
      --audio data/processed/demo/voice_04_label3_happy.wav \
      --face-ckpt results/runs/final_face/ckpt/best.pt \
      --audio-ckpt results/runs/final_audio/ckpt/best.pt \
      --w-face 0.5 --w-audio 0.5

Đầu ra: `results/demo/<ts>/result.json` + `index.html` (mở offline 100%).

Đặc tả chi tiết: docs/demo.md
Kế hoạch triển khai: docs/plan_remaining.md (bước 4.1 → 4.2)
"""

__all__ = ["__main__"]
