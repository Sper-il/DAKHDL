# Mục lục tài liệu Emotion Fusion

> Mọi tài liệu project đều nằm ở đây. Root chỉ giữ `README.md`.

## Define (hiểu bài toán)
- `description.md` — mô tả project: tên, problem, users, input/output, Must/Should/Could, success criteria.
- `progress_status.md` — single source of truth: Project Context (Define 6 mục) + Architecture Snapshot (Design 7 mục) + Module Log.

## Design (hiểu kiến trúc)
- `architecture.md` — sơ đồ late fusion 2 nhánh (2 model duy nhất).
- `data-flow.md` — luồng raw → processed → splits → train → eval → report → demo.
- `api.md` — API nội bộ giữa các module.
- `models.md` — model card chi tiết Face-CNN + Audio-CNN + fusion.
- `data.md` — quy ước thư mục dữ liệu + số liệu thật theo checkpoint.
- `eda.md` — phân tích khám phá dữ liệu: FER2013 gốc (mặt) + 3 nguồn audio (RAVDESS/CREMA-D/ASVP-ESD), kèm chẩn đoán domain shift nhánh tiếng.
- `decisions.md` — log quyết định kỹ thuật.

## Vận hành (chạy project)
- `setup.md` — cài đặt môi trường từ máy sạch.
- `runbook.md` — sổ vận hành end-to-end: split → sanity → train → eval → visualize → demo.
- `training.md` — quy trình huấn luyện 2 nhánh (2 CLI, 2 bộ config).
- `evaluation.md` — đánh giá 2 lớp model + pipeline.
- `visualization.md` — render `report.html` offline + **sơ đồ luồng xử lý dữ liệu** (`docs/figures/`).
- `demo.md` — demo 1 lệnh sinh JSON + `index.html`.

## Quản trị
- `plan_remaining.md` — 📋 plan công việc còn lại theo 4 bước (1 Train+tuning · 2 Eval · 3 Visualize · 4 Demo) + phân công cho thành viên.
- `AI_Usage.md` — hồ sơ sử dụng AI trung thực.
- `CHANGELOG.md` — lịch sử thay đổi.

## Tham chiếu (không phải tài liệu chính)
- `../MODEL_WORKFLOW.md` — tài liệu kỹ thuật lịch sử của các lần train (giữ số liệu minh bạch học thuật).
- `../PROMPTING_LOG.md` + `../PROMPTING_LOG.csv` — nhật ký các prompt đã dùng với AI.

## Tra cứu nhanh — câu hỏi thường gặp

| Câu hỏi | Trả lời | File |
|---|---|---|
| Nhánh tiếng đạt bao nhiêu? Vì sao chưa đạt 0,70? | 0,6480 accuracy / 0,6411 macro-F1. Nút thắt là **domain shift giữa 3 corpus** (ASVP 70,6 % / CREMA-D 59,3 % / RAVDESS 57,5 %), không phải overfit nặng hay lớp chết | `evaluation.md` mục 7d |
| Config có khớp checkpoint không? | ✅ Khớp 100 % — `load_state_dict` missing=0 unexpected=0 cho cả 2 nhánh | `decisions.md` D-18 |
| Mel-spectrogram dùng chuẩn nào? | **librosa**, min -80 dB, khớp tuyệt đối với web client | `data.md` mục 4b |
| Hyperparameter tuning đã làm chưa? | ⏳ **Code đã có** (`src/training/tuner.py`, `configs/tuning_space.yaml`, hỗ trợ `variant`) — **chưa chạy train thật** (cần GPU + dữ liệu đầy đủ, đang ở máy khác) | `plan_remaining.md` khối T · `training.md` mục 5 |
ariant\) — **chưa chạy train thật** (cần GPU + dữ liệu đầy đủ, đang ở máy khác) | \plan_remaining.md\ khối T · \	raining.md\ mục 5 |
| Model dùng bao nhiêu tham số? | FaceCNN 11.173.831 · AudioCNN 1.206.439 — **đúng 2 model** | `models.md` |
| Chạy lại thì dùng lệnh nào? | `python -m src.training.train_cli --config configs/face.yaml` (CLI đã tạo ra checkpoint thực tế) | `training.md` mục 4 |
| Sơ đồ luồng xử lý dữ liệu để chèn vào báo cáo? | `docs/figures/data_pipeline_audio.png` + `data_pipeline_face.png` — sinh bằng `python -m src.evaluation.plot_pipeline --branch both` | `visualization.md` mục 7 |
