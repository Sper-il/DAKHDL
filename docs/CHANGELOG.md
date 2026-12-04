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
- **VISUALIZE + DEMO**: viết `src/evaluation/visualize.py` + `visualize_html.py` (sinh `report.html` offline ~256 KB) và `src/demo/__main__.py` (demo 1 lệnh → `result.json` + `index.html`); thêm `tests/unit/test_visualize_and_demo.py` (20 test).
- **Đồng bộ toàn bộ docs theo code thật**: quét 19 file docs + README, đối chiếu từng khẳng định với code / checkpoint / config thật; sửa trạng thái VISUALIZE·DEMO (đã làm), mô tả **đúng 2 model** (ResNet-18 + VGG4, bỏ `part_head`/`tone_head`), số liệu dataset thật của checkpoint (mặt: tập cân bằng 10k — 49.000/10.500/10.500; tiếng: 21.109 mẫu), schema `metrics.json` vs `results.json`, 2 CLI train + 2 bộ config, đánh dấu hyperparameter tuning là **chưa triển khai**; sửa `configs/model_config.yaml` (`weighted_average` → `geometric`) và `configs/{face,audio}.yaml` cho khớp checkpoint.
- **Đồng bộ 100 % siêu tham số train với checkpoint** (D-18): `configs/face.yaml` (`input_size 96`, `dropout 0.35`, `lr 0.0001`, `weight_decay 0.0005`, `class_weight none`, `epochs 20`), `configs/audio.yaml` (`dropout 0.45`, `weight_decay 0.001`, `freq_mask 24`, `time_mask 32`), `configs/model_config.yaml` (`face.input_size 96`, `face.dropout 0.35`, `audio.dropout 0.45`); sửa `src/training/__main__.py` truyền `input_size` cho `build_model` (trước đó mặt luôn train 48×48). Verify `load_state_dict` → missing=0, unexpected=0 cho cả 2 nhánh.
- **Chốt chuẩn Mel-spectrogram** (D-19): đo trực tiếp trên WAV demo → `make_processed.py` (librosa, min -80 dB) khớp tuyệt đối với web client (`max_abs_diff = 0.000000`), còn `prepare_data10k.py` (torchaudio, min -61,9 dB) lệch chuẩn. Ghi mục 4b trong `docs/data.md`.
- **Chẩn đoán nhánh tiếng** (mục 7d `docs/evaluation.md`, mục 2b `docs/eda.md`): nút thắt là **domain shift giữa 3 corpus** (ASVP 70,57 % / CREMA-D 59,26 % / RAVDESS 57,50 %), không phải overfit nặng hay lớp chết — F1 7 lớp đều 0,589–0,704, `precision < recall` ở disgust/sad/fear.
- **Đính chính claim "đã triển khai" cho khối T** (D-20): `src/models/architectures.py` và `architecture.py` **không có** tham số `variant`; `src/training/__main__.py` **không có** subcommand `tune`. Sửa bảng trạng thái trong `plan_remaining.md`, `training.md`, `models.md` và đánh dấu các lệnh `tune` là đặc tả thiết kế.
- Sửa tham chiếu 10 lớp còn sót trong `plan_remaining.md` (confusion matrix 10×10 → 7×7, `probs_fused` 10 → 7 phần tử) và DoD → đánh dấu đúng trạng thái từng tiêu chí.
