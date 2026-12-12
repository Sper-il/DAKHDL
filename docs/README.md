# Mục lục tài liệu Emotion Fusion

> Mọi tài liệu project đều nằm ở đây. Root chỉ giữ `README.md` + 2 file audit (`MODEL_WORKFLOW.md`, `PROMPTING_LOG.{md,csv}`).

## Define (hiểu bài toán)
- `description.md` — mô tả project: tên, problem, users, input/output, Must/Should/Could, success criteria.
- `progress_status.md` — single source of truth: Project Context (Define 6 mục) + Architecture Snapshot (Design 7 mục) + Module Log + Decisions Log + Risks.
- `de-bai-mon-hoc.md` — nguyên văn đề bài môn học (1 dòng) làm căn cứ đối chiếu phạm vi.

## Design (hiểu kiến trúc)
- `architecture.md` — sơ đồ late fusion 2 nhánh (2 model duy nhất).
- `data-flow.md` — luồng raw → processed → splits → train → eval → report → demo.
- `api.md` — API nội bộ giữa các module.
- `models.md` — model card chi tiết Face-CNN + Audio-CNN + fusion.
- `data.md` — quy ước thư mục dữ liệu + số liệu thật theo checkpoint + chuẩn Mel-spectrogram canonical.
- `eda.md` — phân tích khám phá dữ liệu: FER2013 gốc (mặt) + 3 nguồn audio (RAVDESS/CREMA-D/ASVP-ESD) + chẩn đoán domain shift nhánh tiếng.
- `decisions.md` — log quyết định kỹ thuật (D-01 → D-25).

## Vận hành (chạy project)
- `setup.md` — cài đặt môi trường từ máy sạch.
- `runbook.md` — sổ vận hành end-to-end: split → sanity → train → eval → visualize → demo.
- `training.md` — quy trình huấn luyện 2 nhánh (2 CLI, 2 bộ config).
- `evaluation.md` — đánh giá 2 lớp model + pipeline, phân tích per-class và theo nguồn thu âm.
- `visualization.md` — render `report.html` offline + **sơ đồ luồng xử lý dữ liệu** (`docs/figures/`).
- `demo.md` — demo 1 lệnh sinh JSON + `index.html`; app realtime camera + micro.

## Chạy trên Google Colab (GPU T4)
- `colab_notebook.md` — quy trình notebook `train_colab.ipynb` / `tune_*_colab.ipynb`, generator + bộ script kiểm tra.
- `colab_t4.md` — tối ưu hiệu năng T4 (AMP, `torch.compile`, batch auto-tune) và `scripts/colab_perf_check.py`.
- `spec_tuning.md` — đặc tả khối T: grid search, `configs/tuning_space.yaml`, cách chạy `tuner.py`.

## Quản trị
- `plan_remaining.md` — 📋 plan công việc còn lại theo 4 bước (1 Train+tuning · 2 Eval · 3 Visualize · 4 Demo) + phân công cho thành viên.
- `AI_Usage.md` — hồ sơ sử dụng AI trung thực (7 mục chuẩn).
- `CHANGELOG.md` — lịch sử thay đổi.

## Tham chiếu (không phải tài liệu chính)
- `../MODEL_WORKFLOW.md` — tài liệu kỹ thuật chi tiết: sơ đồ luồng, ký hiệu toán học, tham số từng lớp, hiệu năng lịch sử (Lần 1 `20261115` vs Lần 2 `20261117`) và checkpoint hiện hành.
- `../PROMPTING_LOG.md` + `../PROMPTING_LOG.csv` — nhật ký các prompt đã dùng với AI (2 file khớp 1-1, sinh CSV bằng `python scripts/sync_prompting_log.py`).
- `scripts/oneoff/README.md` — danh mục script dùng một lần (phân tích khả thi, MILP/CP-SAT cân bằng split, vẽ EDA), giữ lại để tái lập số liệu.

## Tra cứu nhanh — câu hỏi thường gặp

| Câu hỏi | Trả lời | File |
|---|---|---|
| Nhánh tiếng đạt bao nhiêu? Vì sao chưa đạt 0,70? | 0,6480 accuracy / 0,6411 macro-F1. Nút thắt là **domain shift giữa 3 corpus** (ASVP 70,57 % / CREMA-D 59,26 % / RAVDESS 57,50 %), không phải overfit nặng hay lớp chết | `evaluation.md` mục 7d |
| Config có khớp checkpoint không? | ✅ Khớp 100 % — `load_state_dict` missing=0 unexpected=0 cho cả 2 nhánh | `decisions.md` D-18 |
| Mel-spectrogram dùng chuẩn nào? | **librosa**, `n_fft=2048`, `hop=512`, `power_to_db(ref=max, top_db=80)` → [-80, 0] dB, khớp tuyệt đối với web client | `data.md` mục 4b |
| Hyperparameter tuning đã làm chưa? | ⏳ **Code đã có** (`src/training/tuner.py`, `configs/tuning_space.yaml`, hỗ trợ `variant`) — **chưa chạy train thật** (cần GPU + dữ liệu đầy đủ, đang ở máy khác) | `plan_remaining.md` khối T · `training.md` mục 5 · `spec_tuning.md` |
| Model dùng bao nhiêu tham số? | FaceCNN 11.173.831 · AudioCNN 1.206.439 — **đúng 2 model** | `models.md` |
| Chạy lại thì dùng lệnh nào? | `python -m src.training.train_cli --config configs/face.yaml` (CLI đã tạo ra checkpoint thực tế) | `training.md` mục 4 |
| App realtime camera + micro chạy sao? | `bash scripts/run_realtime.sh` (Linux/Mac) hoặc `python -m src.demo.realtime_app` (Windows) — file Haar cascade nằm ở `src/demo/assets/` | `demo.md` mục 7 |
| Web client deploy thế nào? | `cd web && npm install && npm run dev`; build production tự chạy `prebuild` copy WASM (`web/scripts/copy-wasm.mjs`) | `../README.md` mục 6 |
| Sơ đồ luồng xử lý dữ liệu để chèn vào báo cáo? | `docs/figures/data_pipeline_audio.png` + `data_pipeline_face.png` — sinh bằng `python -m src.evaluation.plot_pipeline --branch both` | `visualization.md` mục 7 |
