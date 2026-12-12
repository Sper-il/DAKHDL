# Hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning

> Single source of truth cho **đang làm gì, tại sao, và đã làm được gì**.
> Cập nhật lần cuối: 2026-12-12 (dọn & sắp xếp lại cấu trúc repo — tách `scripts/oneoff/`, gom asset demo, xoá file rỗng/chết, đồng bộ lại toàn bộ docs & audit log — D-26)

## Project Context (Phase 1 — DEFINE)
| Trường | Giá trị |
|--------|---------|
| Tên đầy đủ | Nghiên cứu và xây dựng hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning |
| Slug | `emotion-fusion` |
| Tagline | Nhận diện cảm xúc từ ảnh khuôn mặt và giọng nói bằng Deep Learning với fusion muộn; web client realtime chạy hoàn toàn trên trình duyệt bằng ONNX Runtime Web. |
| Bài toán | Phân loại (classification) cảm xúc từ 2 modalities. **Thang 7 lớp cơ bản** là thang chuẩn của project: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6). Nhánh mặt: ResNet-18 trên ảnh xám; nhánh tiếng: CNN 4 khối trên phổ Mel 128×128; gộp xác suất bằng late fusion. Quan trọng vì cảm xúc là tín hiệu cốt lõi trong tương tác người–máy. |
| Người dùng mục tiêu | Sinh viên thực hiện đồ án và giảng viên chấm bài; nhà nghiên cứu AI cần baseline đa mô hình gọn nhẹ. Bối cảnh: chạy local GPU trong phòng lab (fallback CPU-only), xem kết quả qua `report.html`, demo 1 lệnh. Kỳ vọng output: nhãn cảm xúc + phân bố xác suất (mặt/tiếng/fusion) + độ trễ suy luận. |
| Input | **Nhánh mặt:** ảnh xám 48×48 (nội suy 96×96), bộ cân bằng 10k — 49.000 train / 10.500 val / 10.500 test. **Nhánh tiếng:** WAV 16 kHz mono 3–5 s → chuẩn hoá 4 s → Mel 128×128, 21.109 mẫu gộp RAVDESS + CREMA-D + ASVP-ESD. **Web client:** webcam 96×96 + microphone 16 kHz, xử lý hoàn toàn client-side. |
| Output | JSON: `{ emotion, confidence, probs_face, probs_audio, probs_fused, inference_time_ms }` + `report.html` trong `results/runs/<ts>/` và `index.html` rút gọn trong `results/demo/<ts>/`. |
| Tính năng cốt lõi | Must: data pipeline mặt + tiếng, Face-CNN + Audio-CNN + late fusion, eval 2 lớp, `report.html` offline, demo 1 lệnh. Should: confusion matrix per-class + 5 case tệ nhất, webcam/micro realtime, `index.html` demo. Could: export ONNX, Gradio UI, API FastAPI. Out of scope MVP: nhiều người cùng ảnh, video dài, 4 nhãn ASVP còn lại (pleasure/pain/disappointment/breath), mobile/edge yếu. |
| Tech construction | PyTorch 2.x, torchvision, librosa, scikit-learn, matplotlib (vẽ PNG rồi nhúng base64, không CDN), TensorBoard. Chạy local GPU (fallback CPU-only), batch offline. **Web client:** React 18 + Vite 6 + TypeScript, `onnxruntime-web/wasm` (WASM SIMD 14,8 MB, model nén INT8/FP16, preload + Cache API `v2`) + `@mediapipe/tasks-vision` (FaceLandmarker), suy luận 100% trong trình duyệt, sẵn sàng deploy Vercel. |
| Tiêu chí đánh giá | Model level: Accuracy ≥ 0,65 (mặt), ≥ 0,60 (tiếng), F1 macro ≥ 0,60, fusion ≥ 0,70 và hơn nhánh đơn tốt nhất ≥ 3 điểm. Pipeline: latency end-to-end ≤ 200 ms/mẫu trên GPU, `report.html` < 10 MB mở offline được. Không leakage speaker. |

## Architecture Snapshot (Phase 2 — DESIGN)
- System architecture: late fusion 2 nhánh độc lập trên **thang 7 lớp**, gặp nhau khi fusion. Chi tiết xem `docs/architecture.md`.
- Modules: `data` (load/augment/split mặt + tiếng, map nguồn) | `models` (**2 model duy nhất**: `FaceCNN` ResNet-18 1 kênh, `AudioCNN` VGG-style 4 khối; `fusion`) | `training` (`trainer.py` chuẩn skill + `trainer_legacy.py` giàu log) | `evaluation` (metrics + CLI + visualize + visualize_html) | `demo` (`python -m src.demo`) | `web` (React client realtime).
- Folder structure: theo chuẩn skill (`templates/folder-structure.md`) — `data/{raw,processed,splits}`, `src/{data,models,training,evaluation,demo}`, `configs/`, `results/{runs,demo}`, `docs/`, `tests/{unit,integration}`, `web/` (client React).
- Data flow: `raw → processed → splits → train → predictions → results/runs/<ts>/{metrics.json, report.html}` (batch offline). Chi tiết xem `docs/data-flow.md`.
- Interfaces / APIs: `FaceDataset → {image [1,48,48], label 0-6}`; `AudioDataset → {mel [1,128,128], label 0-6}`; `FaceCNN → logits [B,num_classes]`; `AudioCNN → logits [B,num_classes]`; `fuse_probs(p_face, p_audio, w_face, w_audio) → probs_fused` (căn theo `min` số lớp + chuẩn hoá tổng = 1). Chi tiết xem `docs/api.md`.
- Milestones: W1 scaffold + Define/Design ✅ | W2 data pipeline ✅ | W3 models + train baseline ✅ (7 lớp, 2 model) | W4 eval ✅ + `report.html` ✅ | W5 demo ✅ + README + nộp bài ⏳.
- Technical risks: xem bảng `Risks & Mitigations` bên dưới.

## Active Module: Thu về thang 7 lớp cảm xúc + hoàn thiện VISUALIZE & DEMO
- **Describe** — Loại bỏ 3 lớp mở rộng (contempt, boredom, excited) khỏi toàn bộ thiết kế: code Python, web client, config, docs. Thiết kế và checkpoint thực tế trở về cùng thang 7 lớp.
- **Goal / purpose** — Đồng bộ thiết kế với dữ liệu và checkpoint thực tế; loại bỏ mọi lớp "chết" (UI 10 lớp nhưng model chỉ 7 lớp, 3 lớp luôn xác suất 0).
- **Pipeline** `quyết định → sửa code → sửa docs → test → build web → commit`.
- **How / experiment plan (sub-tasks)**
  - [x] `src/data/labels.py` — danh sách nhãn 10 → 7 lớp.
  - [x] `src/data/make_splits.py` — bỏ 3 mã cảm xúc đã loại khỏi `ASVP_MAP`; `src/data/download_asvp.py` cập nhật docstring.
  - [x] Xoá `src/data/add_face_extra.py` (chỉ phục vụ 3 lớp mới) và `configs/face_10c.yaml`.
  - [x] `src/models/architecture.py` + `src/models/__main__.py` — default `num_classes` 10 → 7.
  - [x] `configs/{model,data}_config.yaml` + `configs/face.yaml` — `num_classes: 7`, `labels` 7 phần tử.
  - [x] Web client: `types/emotion.ts` (bỏ 3 lớp khỏi `EmotionKey`/`EMOTION_KEYS`/`EMOTION_INFO`), `config/runtimeModel.ts` (`UI_NUM_CLASSES` 10 → 7).
  - [x] Web client: chuyển logic AU-boost và pitch-prosody sang lớp 7 tương đương (`excited`→`happy`, `contempt`→`disgust`, `boredom`→`neutral`).
  - [x] `web/public/demo_samples/manifest.json` — bỏ 6 mục demo của 3 lớp đã loại.
  - [x] Cập nhật toàn bộ `docs/*.md` + `README.md` theo thang 7 lớp.
  - [x] Viết `src/evaluation/visualize.py` + `visualize_html.py` sinh `report.html` (bước 3 của `docs/plan_remaining.md`).
  - [x] Viết `src/demo/__main__.py` — demo 1 lệnh (bước 4 của `docs/plan_remaining.md`).
- **Status** — Describe ✅ / Generate ✅ / Review ✅ / Run ✅ / Test ✅ / Refactor ✅ / Commit ✅
- **Ghi chú** — Ba lớp mở rộng bị loại vì: `contempt` không có ground truth thật ở nhánh mặt, `boredom` chỉ 358 ảnh, `excited` nhánh mặt chỉ là proxy từ ảnh `happy` (AffectNet) → dùng làm nhãn sẽ là nhiễu. ASVP-ESD vẫn giữ đóng góp lớp `surprise` (mã 08) cho nhánh tiếng.
- **Kết quả chạy thật (2026-12-04)**
  - `python -m src.evaluation.visualize --run-dir results/runs/<ts>` → sinh 8 PNG vào `plots/` + `report.html` (đã kiểm tra: 256 KB, 6 ảnh base64, 0 placeholder sót, 0 URL ngoài).
  - `python -m src.demo --image ... --audio ... --face-ckpt ... --audio-ckpt ...` → `result.json` (đủ `emotion`, `confidence`, `probs_fused` 7 phần tử tổng = 1, `inference_time_ms`) + `index.html`.
  - `pytest tests/unit -q` → **102 passed, 3 skipped** (số hiện tại sau các đợt bổ sung test).
- **DoD checklist** — xem `checklists/dod.md`

## Module Log
| # | Module | Ngày | Status | Commit | Ghi chú |
|---|--------|------|--------|--------|---------|
| 0 | Scaffold + Define/Design | 2026-11-01 | ✅ | — | folders + docs/progress_status + README + docs/AI_Usage + configs |
| 1 | data (mặt + tiếng) | 2026-11-01 | ✅ | — | FER 35.887 mẫu + RAVDESS 1.440 WAV, split seed 42 |
| 2 | models (face_cnn + audio_cnn + fusion) | 2026-11-01 | ✅ | — | face ~11,17M + audio ~1,21M tham số |
| 3 | training | 2026-11-01 | ✅ | — | `trainer.py` chuẩn skill + `trainer_legacy.py` giàu log |
| 4 | docs bổ sung | 2026-11-01 | ✅ | — | 19 file docs + README index |
| 5 | EDA dữ liệu | 2026-11-01 | ✅ | — | `notebooks/`, plots `results/eda/`, `docs/eda.md` |
| 6 | data ASVP-ESD | 2026-11-09 | ✅ | `191e804` | gộp 3 nguồn, split theo speaker |
| 7 | Define/Design rà soát lần 2 | 2026-11-09 | ✅ | `e75ca1b` | viết lại description + architecture + api |
| 8 | data ảnh extra nhánh mặt | 2026-11-15 | ✅ | — | `src/data/add_face_extra.py`: 3.904 ảnh cho lớp 7–9 (đã xoá ở module 17) |
| 9 | Define/Design rà soát lần 3 | 2026-11-15 | ✅ | — | đồng bộ docs theo thang 10 lớp (đã thu về 7 lớp ở module 17) |
| 10 | Triển khai EVAL | 2026-11-15 | ✅ | — | `src/evaluation/{metrics,data,__main__}.py` — suy `num_classes` từ checkpoint |
| 11 | Plan công việc còn lại | 2026-11-15 | ✅ | — | `docs/plan_remaining.md` |
| 12 | Đồng bộ docs theo trạng thái | 2026-11-15 | ✅ | — | `scripts/check_pending_modules.py` + test |
| 13 | Bổ sung khối T — hyperparameter tuning | 2026-11-15 | ⏳ | — | **cập nhật 2026-12-08**: grid search 4 HP × 4 giá trị = 256 tổ hợp/nhánh, 15 epoch/trial (xem D-24). Code đã có, **chưa chạy train thật** |
| 14 | Web client React realtime | 2026-11-17 | ✅ | — | `web/` ONNX Runtime Web + MediaPipe; fix lỗi protobuf (export ONNX hợp lệ) |
| 15 | Bảo toàn công việc chưa commit | 2026-12-04 | ✅ | `144d6df` | commit skill files + `src/evaluation/` + `src/fusion.py` + `configs/eval_config.yaml` + `plan_remaining.md` |
| 16 | **Tái cấu trúc project theo chuẩn skill** | 2026-12-04 | ✅ | `042bc1f` | gộp `docs/`+`tests/`+`configs` từ `main`; dọn file trùng lặp; `src/` chia 5 module; `Run/` → `results/runs/<ts>/`; `.gitignore` + docs viết lại theo số liệu thật |
| 17 | **Thu về thang 7 lớp cảm xúc** | 2026-12-04 | ✅ | — | bỏ 3 lớp mở rộng khỏi code Python + web client + config + toàn bộ docs; xoá `add_face_extra.py` + `face_10c.yaml` |
| 18 | **VISUALIZE + DEMO (bước 3 & 4)** | 2026-12-04 | ✅ | — | `src/evaluation/visualize.py` (confusion matrix, loss curve, F1 từng lớp, weight curve), `src/evaluation/visualize_html.py` (`report.html` offline), `src/demo/__main__.py` (CLI 1 lệnh); `tests/unit/test_visualize_and_demo.py` 20 test |
| 19 | **Dọn file thừa + chuyển script gốc vào `src/`** | 2026-12-04 | ✅ | — | xoá `web/scripts/` (11 file trùng lặp), `plan_remaining.md` ở gốc, `configs/audio_datviet*.yaml`, `Run/` (195 MB trùng lặp); chuyển `train.py`→`src/training/train_cli.py`, `evaluate.py`→`src/evaluation/evaluate_cli.py`, `fuse_eval.py`→`src/evaluation/fuse_cli.py`, `app_realtime_fusion.py`→`src/demo/realtime_app.py`, `emotion_predictor.py`→`src/demo/emotion_predictor.py`; sửa import tương đối + đường dẫn tại 6 file docs |
| 20 | **Đồng bộ toàn bộ docs theo code thật** | 2026-12-04 | ✅ | — | quét 19 file docs + README, đối chiếu từng khẳng định với code/checkpoint/config thật; sửa: trạng thái VISUALIZE/DEMO (đã làm), 2 model duy nhất (ResNet-18 + VGG4, bỏ `part_head`/`tone_head`), dataset thật (mặt 10k cân bằng 49k/10,5k/10,5k), schema `metrics.json` vs `results.json`, 2 CLI train + 2 bộ config, tuning chưa triển khai, fusion accuracy 0,8292 |
| 21 | **Gộp nhánh `origin/main` vào `main` local** | 2026-12-04 | ✅ | `6ef757c` | Hai lịch sử tách rời hoàn toàn (không có merge base) → dùng `git merge --allow-unrelated-histories`. Giữ bản local cho 55 file conflict (code/docs đã rà soát), nhận 153 file mới từ remote (scripts Colab T4, mel cache, tuner, variant search, docs Colab, `configs/tuning_space.yaml`, data demo 2,35 MB). Sửa thêm: `build_mel_cache.py` n_fft 1024→2048 (D-19), khôi phục API bị ghi đè (`variant` trong `architecture.py`, `mode='waveform'` trong `audio_dataset.py`, `compute_metrics`/`format_report` trong `metrics.py`, `load_model`/`plot_confusion` trong `evaluation/__main__.py`, `mode`/`waveform_sec`/`persistent_workers` trong `dataloaders.py`). Verify: 82 passed / 3 skipped, 5 CLI OK, 0 import lỗi, 2 checkpoint load OK |
| 22 | **Xoá 5 file model phụ, chốt 2 model duy nhất** | 2026-12-07 | ✅ | — | `git rm` `face_cnn.py` (ResNet-50), `face_efficientnet.py`, `face_vit.py`, `audio_lstm.py`, `audio_wav2vec.py`; gỡ khỏi `FACE_VARIANTS`/`AUDIO_VARIANTS`/`tuning_space.yaml`; sửa `TUNING_VARIANT` mặt → `resnet18_gray`. Số tham số khớp checkpoint: face `11.173.831`, audio `1.206.439`. Xem D-22 |
| 23 | **Sửa 6 lỗi chặn Colab T4** | 2026-12-08 | ✅ | — | (1) notebook audio trỏ nhầm bộ 10 lớp → `audio_wav_hq_*` 7 lớp; (2) dead code thống kê phân bố lớp sau `raise SystemExit`; (3) ô eval dùng CLI không tồn tại (`--branch/--out/--ckpt`) → `--face-ckpt`/`--audio-ckpt`; (4) `visualize_html` không có CLI → `visualize`; (5) path Windows tuyệt đối trong manifest → resolve tương đối ở `face_dataset`/`audio_dataset`/`build_mel_cache`; (6) `input_size` (48 vs 96) không truyền cho `build_model` trong `tuner.py`/`baseline.py`. Sửa **tại generator** `scripts/build_tuning_notebooks.py` rồi regenerate cả 2. Verify: compile OK, notebook check 2/2, `verify_colab_fixes.py` **19/19 PASS**. Xem D-23 |
| 24 | **Tối ưu nạp CNN Web (INT8/FP16 + WASM), dọn code thừa, đồng bộ 7 lớp/Word/Slide & deploy Vercel** | 2026-12-12 | ✅ | `a65011c` → `462b57c` | Nén `face_cnn_runs.onnx` INT8 (`42,61 → 10,69 MB`, 3,99x) & `audio_cnn_runs.onnx` FP16 (`4,60 → 2,31 MB`, 1,99x) qua `scripts/optimize_onnx_models.py`; chuyển `onnxruntime-web/wasm` (WASM `29,5 → 14,8 MB`, JS `418 → 77 KB`) + `<link rel="preload">` + Cache API `v2`; dọn code thừa 14 file; đồng bộ Web UI đủ 7 lớp (`disgust`) + 14 mẫu demo; thêm `web/scripts/copy-wasm.mjs` (`prebuild`) & mở `.gitignore` cho model nén để Vercel tự build từ GitHub (`them-chuc-nang-va-fix-loi` + `main`); đồng bộ Word (`MỤC LỤC TIỂU LUẬN.docx`) & Slide 12 trang. Verify: `check_pending_modules.py` OK (36/36), `pytest` 51 passed/3 skipped, `npm run build` 0 lỗi, ONNX 7 lớp OK, Vite HTTP 200 5/5 endpoints. Xem D-25 |
| 25 | **Sắp xếp lại cấu trúc repo + đồng bộ toàn bộ docs & audit log** | 2026-12-12 | ✅ | — | Tách 28 script dùng-một-lần vào `scripts/oneoff/` (kèm README liệt kê công dụng); xoá cặp smoke test `smoke_test.sh` + `make_synthetic_data.py`; chuyển `run_realtime.sh` → `scripts/`, `haarcascade_frontalface_default.xml` → `src/demo/assets/` (sửa 2 chỗ dò đường dẫn), `đề.txt` → `docs/de-bai-mon-hoc.md`; xoá `docs/re.md` (0 byte), `src/models/audio_cnn.py` (bản trùng `AudioCNN`), `src/data/add_face_extra.py` (chết từ D-13); sửa 2 lỗi vỡ bảng + escape `\r` trong `progress_status.md`; sửa `docs/eda.md` + `docs/visualization.md` (sai "script EDA không còn trong repo"); cập nhật `README.md`, `docs/README.md`, `MODEL_WORKFLOW.md`, `PROMPTING_LOG.{md,csv}`. Verify: `check_pending_modules.py` OK (36/36), `pytest` **102 passed / 3 skipped**, `rg` xác nhận 0 tham chiếu gãy. Xem D-26 |

## Decisions Log
| Ngày | Quyết định | Lựa chọn khác | Lý do |
|------|------------|---------------|-------|
| 2026-11-01 | 7 lớp cảm xúc cơ bản cho cả 2 nhánh | 4 cảm xúc gọn / 8 cảm xúc | Khớp FER2013 + RAVDESS/CREMA-D/ASVP, đủ khó mà vẫn đạt accuracy khả thi. |
| 2026-11-01 | FER2013 (mặt) + RAVDESS/CREMA-D/ASVP-ESD (tiếng) | AffectNet + IEMOCAP | Nhẹ, dễ tải, license nghiên cứu, đủ làm MVP trên GPU lab. |
| 2026-11-01 | Late fusion gộp xác suất | Early fusion / chỉ làm mặt | Hai nhánh độc lập dễ train, dễ ablation, đúng yêu cầu đa mô hình. |
| 2026-11-01 | Local GPU + `report.html` offline | Realtime webcam + micro | Chấm bài không cần mạng, ít rủi ro latency, đúng chuẩn skill. |
| 2026-11-09 | ASVP-ESD lấy bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` | Hugging Face `EdwardLin2023/ASVP_ESD` | Script HF đã deprecated, bản Kaggle đủ và đọc được offline. |
| 2026-11-09 | Loại 4 nhãn ASVP (pleasure/pain/disappointment/breath) | Giữ đủ 13 nhãn | 4 nhãn không ánh xạ được vào thang cảm xúc của đề tài. |
| 2026-11-09 | Đọc mel nhanh qua `audio_*_proc.csv` (cột `mel_path`) | Đọc WAV on-the-fly bằng librosa lúc train | Train nhanh hơn, không phụ thuộc librosa lúc train. |
| 2026-11-15 | Random search cho hyperparameter tuning | Grid search 6^6 ≈ 46.656 tổ hợp | 46.656 lần train không khả thi; random search 160 trial/nhánh cho kết quả gần bằng. |
| 2026-12-08 | **Đổi random search → grid search** (4 HP × 4 giá trị = 256 tổ hợp, 15 epoch/trial) | Giữ random search | Yêu cầu đề tài: "4 siêu tham số × 4 giá trị, mỗi cấu hình 15 epoch" + giá trị **có sẵn, không random**. 256 tổ hợp còn khả thi trên T4 (mỗi trial chỉ 15 epoch), và deterministic (chạy lại ra cùng kết quả). Xem D-24. |
| 2026-11-15 | Tune trên val, test chỉ dùng 1 lần cuối | Dùng test để chọn siêu tham số | Chọn cấu hình trên test là rò rỉ test set. |
| 2026-11-17 | Web client dùng ONNX Runtime Web + MediaPipe chạy client-side | Gọi API Python server | Không cần server, latency thấp, demo realtime mở được bằng 1 lệnh `npm run dev`. |
| 2026-11-17 | `web/` là bản authoritative của React app; gốc repo không giữ bản trùng lặp | Giữ cả 2 bản | Bản ở gốc thiếu `src/config/runtimeModel.ts` và dùng sai mean/std audio → build hỏng. |
| 2026-12-04 | **Cấu trúc repo theo `templates/folder-structure.md`**: `src/{data,models,training,evaluation,demo}` + `configs/` + `results/runs/<ts>/` + `docs/` + `tests/`; `web/` giữ làm client | Giữ mọi script ở gốc repo | Skill yêu cầu mỗi module một thư mục, docs cập nhật theo code. |
| 2026-12-04 | **Tái dùng code đã có thay vì viết lại**: giữ cả `trainer.py` (chuẩn skill) và `trainer_legacy.py` (đã train thật), `metrics.py` (PyTorch) và `metrics_legacy.py` (NumPy) | Viết đè lên | Hai bộ khác kiểu API — trainer_legacy ghi log từng tham số, metrics_legacy dùng trong vòng train; xoá đi sẽ mất kết quả đã đạt. |
| 2026-12-04 | **`Run/` → `results/runs/<timestamp>/`** theo convention skill | Giữ `Run/` ở gốc | Skill quy định `results/runs/YYYYMMDD-HHMM/`; giữ `Run/` trong `.gitignore` để không commit trùng. |
| 2026-12-04 | **`main` bị loại, `test-demo` trở thành nhánh chính** | Giữ cả 2 nhánh song song | Nhánh `main` thiếu toàn bộ web client (88 file) và thiếu code đã train thật; đã gộp nội dung `main` vào `test-demo` rồi thay thế. |
| 2026-12-04 | **Thu về thang 7 lớp, bỏ 3 lớp mở rộng (contempt, boredom, excited)** | Giữ thang 10 lớp + train lại | Dữ liệu 3 lớp này không đủ tin cậy (`excited` nhánh mặt là proxy từ `happy`), checkpoint đã train là 7 lớp, web UI 10 lớp khiến 3 lớp luôn có xác suất 0. |
| 2026-12-04 | **Suy `num_classes` từ shape checkpoint thay vì hardcode** | Hardcode 7 ở mọi nơi | Tương thích checkpoint cũ, tránh crash `load_state_dict`. |
| 2026-12-04 | **Cố định 2 model** (ResNet-18 1 kênh + VGG4 4 khối), bỏ nhánh phụ `part_head`/`tone_head` | Giữ model đa đầu 3 vùng / đa dải tần | `state_dict` checkpoint xác nhận không có key `part_head.*`/`tone_head.*`; giữ sẽ mô tả sai so với code. Xem `docs/decisions.md` D-14. |
| 2026-12-04 | **Sửa config cho khớp checkpoint**: `model_config.yaml` `weighted_average`→`geometric`; `face.yaml` `input_size` 48→96, `dropout` 0,2→0,35; `audio.yaml` `dropout` 0,3→0,45 | Giữ config mặc định lệch checkpoint | `weighted_average` sẽ raise `ValueError` trong `fuse_probs`; config lệch khiến train lại ra model khác hẳn. Xem D-15. |
| 2026-12-04 | **Docs nêu dataset thật theo checkpoint** (mặt: tập cân bằng 10k; tiếng: 21.109 mẫu) | Ghi FER2013 35.887 cho cả 2 nhánh | Checkpoint mặt train trên tập 10k, không phải FER2013 gốc — mô tả cũ dẫn tới kết luận sai. Xem D-16. |
| 2026-12-04 | **Đồng bộ 100% siêu tham số train với checkpoint** (mặt: `input_size 96`, `dropout 0.35`, `lr 0.0001`, `wd 0.0005`, `class_weight none`, `epochs 20`; tiếng: `dropout 0.45`, `wd 0.001`, `freq_mask 24`, `time_mask 32`) + sửa `src/training/__main__.py` truyền `input_size` | Giữ config mặc định | Train lại từ config sẽ ra **đúng kiến trúc** checkpoint gốc; trước đó mặt luôn 48×48, augment audio yếu hơn. Verify `load_state_dict` missing=0 unexpected=0. Xem D-18. |
| 2026-12-04 | **Chuẩn hóa quy ước Mel-spectrogram** (D-19): tạo `src/data/mel.py` làm nguồn canonical (librosa, `n_fft=2048`, `power_to_db(ref=max, top_db=80)` → [-80,0] dB); sửa 5 đường sinh mel (`prepare_datviet.py`, `prepare_data10k.py`, `realtime_app.py`, `emotion_predictor.py`, `audio_dataset.py`, `demo/__main__.py`) — **đường realtime lệch 18,7 dB** (torchaudio `ref=1.0` → max +18 dB) gây suy giảm accuracy âm thầm; xóa mọi import `torchaudio`; thêm `librosa`/`scipy`/`soundfile` vào `requirements.txt` (trước thiếu `librosa`); thêm `tests/unit/test_mel_standard.py` (11 test) | Giữ 2 quy ước song song | Mel sai quy ước làm model hỏng âm thầm — không lỗi, không crash, chỉ accuracy rớt. Khớp tuyệt đối với checkpoint + web client. Xem D-19. |
| 2026-12-04 | **Đính chính claim "đã triển khai" cho khối T** — `architectures.py`/`architecture.py` chưa có `variant`, `__main__.py` chưa có subcommand `tune` | Ghi "✅ Sửa xong" | Claim sai làm người đọc tưởng repo hoàn thành; lệnh `tune` được ghi nhưng không chạy được. Xem D-20. |
| 2026-12-04 | **Chẩn đoán nhánh tiếng**: nút thắt là **domain shift giữa 3 corpus** (ASVP 70,6 % / CREMA-D 59,3 % / RAVDESS 57,5 %), không phải overfit nặng hay lớp chết | Tuning siêu tham số thuần | F1 7 lớp đều 0,589–0,704, `precision < recall` ở disgust/sad/fear → dự đoán quá rộng. Ưu tiên augmentation mô phỏng điều kiện ghi âm → train lâu hơn + LR cao hơn → tăng `label_smoothing` → mới đổi kiến trúc. Xem `docs/evaluation.md` mục 7d. |
| 2026-12-07 | **Xoá 5 file model phụ** (`face_cnn.py` ResNet-50, `face_efficientnet.py`, `face_vit.py`, `audio_lstm.py`, `audio_wav2vec.py`) + gỡ khỏi `FACE_VARIANTS`/`AUDIO_VARIANTS`/`tuning_space.yaml`; sửa notebook tuning `TUNING_VARIANT` mặt `resnet50_gray`→`resnet18_gray` | Giữ 5 model phụ làm biến thể tuning | Hệ thống chỉ còn **2 model duy nhất** đúng thiết kế cuối cùng (ResNet-18 1 kênh + VGG-style 4 khối + late fusion) — nhất quán với D-14. **Bug nghiêm trọng**: notebook tuning mặt dùng `resnet50_gray` sẽ train model khác hẳn model đã train (11,17M tham số, khác kiến trúc). Xem `docs/decisions.md` D-22. |
| 2026-12-08 | **Sửa 6 lỗi chặn chạy trên Colab T4**, sửa **tại generator** `scripts/build_tuning_notebooks.py` rồi regenerate cả 2 notebook | Sửa tay file `.ipynb` | Sửa tay notebook sẽ bị ghi đè lần regenerate sau. 6 lỗi: bộ dữ liệu 10 lớp vs model 7 lớp; dead code sau `raise SystemExit`; CLI eval không tồn tại; `visualize_html` không có CLI; path Windows tuyệt đối trong manifest (crash trên Linux); `input_size` 48 vs 96 không truyền cho `build_model` trong `tuner.py`/`baseline.py`. Verify: `verify_colab_fixes.py` **19/19 PASS**. Xem `docs/decisions.md` D-23. |
| 2026-12-12 | **Nén trọng số ONNX (Face INT8 10,69 MB, Audio FP16 2,31 MB) + chuyển `onnxruntime-web/wasm` + `prebuild` copy WASM cho Vercel** | Giữ FP32 45 MB + gói `onnxruntime-web` JSEP 29,5 MB | Giảm ~4x dung lượng model mặt & ~2x WASM/Audio mà không giảm độ chính xác (Face 6/6 top-1 mẫu demo, Audio diff `< 0,001`); nhỏ gọn (~17 MB tổng) nên đẩy trực tiếp lên GitHub để Vercel tự build và chạy mượt trên điện thoại. Xem `docs/decisions.md` D-25. |

## Risks & Mitigations
| Rủi ro | Khả năng | Tác động | Giảm thiểu | Phát hiện |
|--------|----------|----------|------------|-----------|
| FER2013 mất cân bằng (disgust 1,5% train) | Cao | Trung bình | Weighted cross-entropy + augment mặt, báo F1 macro | Phân bố lớp trong report |
| Leakage speaker ở nhánh tiếng | Trung bình | Cao | Split theo speaker seed 42, đã kiểm chứng giao rỗng | So sánh accuracy val/test |
| Fusion đánh giá bằng cặp **ghép giả lập** (ảnh mặt và âm thanh không cùng người) | Chắc chắn | Trung bình | Ghi rõ cảnh báo `PAIRING_NOTE` trong `metrics.json`; không claim là cặp thật | `metrics.json` → `notes` |
| Lệch mean/std giữa Python và web client | Trung bình | Cao | `web/src/config/runtimeModel.ts` là nguồn duy nhất cho web; giá trị export từ checkpoint đã train | So sánh `runtimeModel.ts` với `data_summary.json` |
| VRAM thiếu khi train 2 nhánh | Trung bình | Trung bình | Train riêng từng nhánh, mixed precision | Log GPU trong train |
| `opencv-python >= 5.0` bỏ `cv2.CascadeClassifier` (Haar cascade) | Trung bình | Trung bình | Dùng `FaceDetectorYN` (YuNet) nếu có model ONNX, fallback Haar cho bản OpenCV cũ; `src/demo/realtime_app.py` + `emotion_predictor.py` đã xử lý cả 2 backend. File Haar lưu tại `src/demo/assets/haarcascade_frontalface_default.xml` | Chạy `python -m src.demo.realtime_app --help` |
| Lớp `surprise` ở nhánh tiếng chỉ có ở ASVP → model học "bộ nào thu âm" | Trung bình | Trung bình | Đánh giá kết quả tách theo nguồn (`metrics.json` → theo source) | So sánh ASVP vs RAVDESS/CREMA-D |
| **Nhánh tiếng chưa đạt ngưỡng accuracy 0,70** (thực tế 0,6480, thiếu 5,2 điểm) | Cao | Trung bình | Đã chẩn đoán: nút thắt là **domain shift 3 corpus** (ASVP 70,6 % / CREMA-D 59,3 % / RAVDESS 57,5 %). Ưu tiên augmentation mô phỏng điều kiện ghi âm → train lâu + LR cao hơn → tăng `label_smoothing` → mới đổi kiến trúc. Xem `docs/evaluation.md` mục 7d | `metrics.json` → `branches.audio.passed`; `results.json` → `by_source` |
| **Quy ước Mel-spectrogram lệch giữa nhiều script** (`prepare_datviet.py`, `prepare_data10k.py`, `realtime_app.py`, `emotion_predictor.py` dùng torchaudio; realtime lệch tới 18,7 dB) | Đã xử lý | Cao | ✅ Đã chuẩn hóa 2026-12-04 (D-19): tạo `src/data/mel.py` làm nguồn canonical, mọi đường gọi chung; test `tests/unit/test_mel_standard.py` (11 test) chống tái phát | So sánh `min(mel)` với -80 dB; `pytest tests/unit/test_mel_standard.py` |
| **Chưa đo latency end-to-end trên GPU lab** | Trung bình | Thấp | Đo lại khi có GPU; hiện đã đo latency từng nhánh + fusion trên CPU | `metrics.json` → `e2e_latency_ms` |
| **`configs/model_config.yaml` đặt `fusion.method: weighted_average`** nhưng `fuse_probs` chỉ nhận `arithmetic`/`geometric` | Trung bình | Trung bình | ✅ Đã sửa 2026-12-04 → `geometric` (khớp `configs/eval_config.yaml` và checkpoint thực tế) | `fuse_probs` raise `ValueError` nếu sai |
| **Config mặc định ≠ giá trị checkpoint** (`input_size` 48 vs 96, `dropout` 0,2/0,3 vs 0,35/0,45) | Đã xử lý | — | ✅ Đã sửa 2026-12-04: `configs/face.yaml` + `configs/audio.yaml` + `configs/model_config.yaml` khớp checkpoint, xác minh `load_state_dict` missing=0 unexpected=0 (D-18) | So sánh `ckpt["cfg"]["model"]` với `configs/*.yaml` |

## Open Questions
- [x] Link tải FER2013 và RAVDESS chính thức — đã chốt (xem `docs/data.md`).
- [x] Trọng số late fusion: dùng `tune_on_val: true` — đã chốt, `w_face=0.5` là giá trị tối ưu trên val (xem `eval_config.yaml` + `runs_metadata.json`).
- [x] Ngưỡng pass sau khi đổi sang thang 7 lớp: giữ nguyên (`accuracy_audio: 0.70`) — nhánh tiếng hiện 0,6480. **Đã chẩn đoán 2026-12-04**: nút thắt là domain shift 3 corpus, không phải lỗi code. Đã quyết định đi hướng tuning (giữ ngưỡng 0,70) — xem `docs/evaluation.md` mục 7d.
- [x] Nhánh realtime webcam/micro: đã có ở `web/` → coi là Should, đã làm.
- [x] `src/evaluation/visualize.py` + `visualize_html.py` sinh `report.html` — ✅ đã làm (module 18).
- [x] `src/demo/__main__.py` — demo 1 lệnh — ✅ đã làm (module 18).
- [x] Hyperparameter tuning — **code đã có** (sau merge 2026-12-04, cập nhật 2026-12-08 theo D-24): `src/training/tuner.py` (**grid search `--search grid`** thử hết 256 tổ hợp, `--epochs 15` mặc định), `src/training/variant_search.py`, `src/training/baseline.py`, `src/training/colab_perf.py`, `configs/tuning_space.yaml` (**4 siêu tham số × 4 giá trị = 256 tổ hợp**). `src/models/architecture.py` đã có tham số `variant` + `FACE_VARIANTS`/`AUDIO_VARIANTS`. **Việc chạy train thật trên Colab T4 vẫn còn** (đã chuẩn bị 2 notebook + fallback cache mel).
- [x] **Xoá model phụ, chốt 2 model duy nhất** — ✅ đã làm 2026-12-07: xoá 5 file model phụ, gỡ khỏi variant + `tuning_space.yaml`, sửa `TUNING_VARIANT` trong 2 notebook (mặt: `resnet50_gray` → `resnet18_gray`). Xem `docs/decisions.md` D-22.
- [ ] **Cần chạy trên máy có GPU + dữ liệu audio đầy đủ** — máy hiện tại **không có** `data/raw/{audio,crema,asvp}` (đều gitignore), chỉ còn 6 file demo. Phần train audio đang nằm ở máy khác.
- [ ] Đo latency end-to-end trên GPU lab.
- [x] Sửa `configs/face.yaml` + `configs/audio.yaml` cho khớp giá trị checkpoint (`input_size=96`, `dropout` 0,35/0,45) — ✅ đã làm 2026-12-04, xác minh `load_state_dict` missing=0 unexpected=0 cho cả 2 nhánh.
- [x] Đồng bộ 100% siêu tham số train (lr, weight_decay, class_weight, epochs, augment) với `ckpt["cfg"]` — ✅ đã làm 2026-12-04 (D-18).
- [x] Chốt chuẩn Mel-spectrogram (librosa, -80 dB) khớp web client — ✅ đã làm 2026-12-04 (D-19).

## Definition of Done (áp dụng mỗi module)
- [x] Đúng yêu cầu — cấu trúc theo `templates/folder-structure.md`
- [x] Code chạy end-to-end — `python -m src.models` / `python -m src.data` / `python -m src.training` OK
- [x] Tests pass — `pytest tests/unit`
- [x] Không có secrets / không có artifact lớn (`*.pt`, `params.csv`, `steps.csv` gitignore)
- [x] Code đã self-review — sửa toàn bộ import sau khi di chuyển
- [x] Có thể giải thích được — mọi quyết định trong Decisions Log
- [x] **Docs đã cập nhật theo code mới** — `progress_status.md`, `AI_Usage.md`, `README.md`, `docs/*.md`
- [x] Đã committed (Conventional Commit)
