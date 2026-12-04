# Changelog

## [Unreleased]
- Scaffold project emotion-fusion, chốt Define 6 mục và Design 7 mục.
- Gom toàn bộ tài liệu vào `docs/`, root chỉ giữ `README.md`.
- Bổ sung `docs/models.md`, `docs/training.md`, `docs/evaluation.md`, `docs/visualization.md`, `docs/demo.md`, `docs/setup.md`, `docs/runbook.md`, `docs/decisions.md`, `docs/README.md`.
- EDA dữ liệu: script `notebooks/2026-11-03_eda.py`, plots `results/eda/`, tài liệu `docs/eda.md`.
- Gộp dữ liệu RAVDESS + CREMA-D + ASVP-ESD cho nhánh tiếng, split theo speaker seed 42.
- Train baseline 2 nhánh (face 0,7121 · audio 0,6480 accuracy) + đánh giá fusion.
- Tái cấu trúc repo theo `templates/folder-structure.md`: `src/{data,models,training,evaluation,demo}`, `results/runs/<ts>/`, `docs/`, `tests/{unit,integration}`; `web/` giữ làm client React duy nhất.
- Viết `src/evaluation/` (metrics + CLI + ghép cặp fusion), suy `num_classes` từ shape checkpoint.
- Web client realtime React + Vite + ONNX Runtime Web + MediaPipe, chạy 100% client-side.
- **Thu về thang 7 lớp cảm xúc**: bỏ 3 lớp mở rộng (contempt, boredom, excited) khỏi code Python, web client, config và toàn bộ docs; xoá `src/data/add_face_extra.py` và `configs/face_10c.yaml`.
