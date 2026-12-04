# Hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning

> Single source of truth cho **đang làm gì, tại sao, và đã làm được gì**.
> Cập nhật lần cuối: 2026-12-04 (tái cấu trúc project theo chuẩn skill `ai-fusion-workflow`)

## Project Context (Phase 1 — DEFINE)
| Trường | Giá trị |
|--------|---------|
| Tên đầy đủ | Nghiên cứu và xây dựng hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning |
| Slug | `emotion-fusion` |
| Tagline | Nhận diện cảm xúc từ ảnh khuôn mặt và giọng nói bằng Deep Learning với fusion muộn; web client realtime chạy hoàn toàn trên trình duyệt bằng ONNX Runtime Web. |
| Bài toán | Phân loại (classification) cảm xúc từ 2 modalities. **Thang 10 lớp** là mục tiêu thiết kế: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6), contempt (7), boredom (8), excited (9). Nhánh mặt: ResNet-18 trên ảnh xám; nhánh tiếng: CNN 4 khối trên phổ Mel 128×128; gộp xác suất bằng late fusion. Quan trọng vì cảm xúc là tín hiệu cốt lõi trong tương tác người–máy. |
| Người dùng mục tiêu | Sinh viên thực hiện đồ án và giảng viên chấm bài; nhà nghiên cứu AI cần baseline đa mô hình gọn nhẹ. Bối cảnh: chạy local GPU trong phòng lab (fallback CPU-only), xem kết quả qua `report.html`, demo 1 lệnh. Kỳ vọng output: nhãn cảm xúc + phân bố xác suất (mặt/tiếng/fusion) + độ trễ suy luận. |
| Input | **Nhánh mặt:** ảnh xám 48×48 (FER2013 + ảnh extra 3 lớp mới). **Nhánh tiếng:** WAV 16 kHz mono 3–5 s → chuẩn hoá 4 s → Mel 128×128 (RAVDESS + CREMA-D + ASVP-ESD). **Web client:** webcam 96×96 + microphone 16 kHz, xử lý hoàn toàn client-side. |
| Output | JSON: `{ emotion, confidence, probs_face, probs_audio, probs_fused, inference_time_ms }` + `report.html` trong `results/runs/<ts>/` và `index.html` rút gọn trong `results/demo/<ts>/`. |
| Tính năng cốt lõi | Must: data pipeline mặt + tiếng, Face-CNN + Audio-CNN + late fusion, eval 2 lớp, `report.html` offline, demo 1 lệnh. Should: confusion matrix per-class + 5 case tệ nhất, webcam/micro realtime, `index.html` demo. Could: export ONNX, Gradio UI, API FastAPI. Out of scope MVP: nhiều người cùng ảnh, video dài, 4 nhãn ASVP còn lại (pleasure/pain/disappointment/breath), mobile/edge yếu. |
| Tech construction | PyTorch 2.x, torchvision, librosa, scikit-learn, matplotlib (vẽ PNG rồi nhúng base64, không CDN), TensorBoard. Chạy local GPU (fallback CPU-only), batch offline. **Web client:** React 18 + Vite 6 + TypeScript, `onnxruntime-web` (WASM/WebGPU) + `@mediapipe/tasks-vision` (FaceLandmarker), suy luận 100% trong trình duyệt. |
| Tiêu chí đánh giá | Model level: Accuracy ≥ 0,65 (mặt), ≥ 0,60 (tiếng), F1 macro ≥ 0,60, fusion ≥ 0,70 và hơn nhánh đơn tốt nhất ≥ 3 điểm. Pipeline: latency end-to-end ≤ 200 ms/mẫu trên GPU, `report.html` < 10 MB mở offline được. Không leakage speaker. |

## Architecture Snapshot (Phase 2 — DESIGN)
- System architecture: late fusion 2 nhánh độc lập trên **thang 10 lớp**, gặp nhau khi fusion. Chi tiết xem `docs/architecture.md`.
- Modules: `data` (load/augment/split mặt + tiếng, map nguồn) | `models` (`FaceCNN` ResNet-18, `AudioCNN` 4 khối, `fusion`) | `training` (`trainer.py` chuẩn skill + `trainer_legacy.py` giàu log) | `evaluation` (metrics + CLI + visualize + visualize_html) | `demo` (`python -m src.demo`) | `web` (React client realtime).
- Folder structure: theo chuẩn skill (`templates/folder-structure.md`) — `data/{raw,processed,splits}`, `src/{data,models,training,evaluation,demo}`, `configs/`, `results/{runs,demo}`, `docs/`, `tests/{unit,integration}`, `web/` (client React).
- Data flow: `raw → processed → splits → train → predictions → results/runs/<ts>/{metrics.json, report.html}` (batch offline). Chi tiết xem `docs/data-flow.md`.
- Interfaces / APIs: `FaceDataset → {image [1,48,48], label 0-9}`; `AudioDataset → {mel [1,128,128], label 0-9}`; `FaceCNN → logits [B,num_classes]`; `AudioCNN → logits [B,num_classes]`; `fuse_probs(p_face, p_audio, w_face, w_audio) → probs_fused` (căn theo `min` số lớp + chuẩn hoá tổng = 1). Chi tiết xem `docs/api.md`.
- Milestones: W1 scaffold + Define/Design ✅ | W2 data pipeline ✅ | W3 models + train baseline ✅ (7 lớp) | W3.5 mở rộng 10 lớp + tuning ⏳ | W4 eval + `report.html` ⏳ | W5 demo + README + nộp bài ⏳.
- Technical risks: xem bảng `Risks & Mitigations` bên dưới.

## Active Module: Tái cấu trúc project theo chuẩn skill + mở rộng lên thang 10 lớp
- **Describe** — Đưa repo về đúng cấu trúc `templates/folder-structure.md`, loại bỏ file trùng lặp, gộp `Run/` vào `results/runs/<ts>/`, cập nhật docs theo số liệu thật.
- **Goal / purpose** — Repo dễ đọc, dễ chạy, docs khớp code; mở đường cho bước train 10 lớp tiếp theo.
- **Pipeline** `audit → di chuyển → sửa import → test → cập nhật docs → commit`.
- **How / experiment plan (sub-tasks)**
  - [x] Bảo toàn toàn bộ công việc chưa commit (`src/evaluation/`, `src/fusion.py`, `configs/eval_config.yaml`, skill files) → commit `144d6df`.
  - [x] Mang `docs/` (19 file), `tests/` (3 file), `configs/{data,model,train}_config.yaml` từ nhánh `main` sang `test-demo`.
  - [x] Xoá bản React trùng lặp ở gốc repo (thiếu `runtimeModel.ts`, sai mean/std audio) — giữ `web/` làm bản authoritative.
  - [x] Dọn `web/` khỏi file trùng lặp với gốc (`train.py`, `evaluate.py`, `fuse_eval.py`, `emotion_predictor.py`, `app_realtime_fusion.py`, `PROMPTING_LOG.*`, `README.md`, `configs/`, `notebooks/`, `src/*.py`).
  - [x] Di chuyển code Python vào `src/{data,models,training,evaluation}` theo convention skill.
  - [x] Sửa toàn bộ import tương đối sau khi di chuyển.
  - [x] Gộp `Run/` → `results/runs/{20261117-063812, 20261202-055803, 20261204-0100}`.
  - [x] Viết lại `.gitignore` theo chuẩn skill (giữ `metrics.json`/`config.yaml`, bỏ `*.pt`/`params.csv`).
  - [x] Cập nhật `docs/progress_status.md`, `docs/AI_Usage.md`, `README.md` theo số liệu thật.
  - [ ] Train full 2 nhánh trên thang 10 lớp (bước tiếp theo — xem `docs/plan_remaining.md`).
- **Status** — Describe ✅ / Generate ✅ / Review ✅ / Run ✅ / Test ✅ / Refactor ✅ / Commit ⏳
- **Ghi chú** — Checkpoint hiện có là **7 lớp** (`results/runs/*/results.json` ghi `num_classes: 7`), *khác* với thiết kế 10 lớp trong docs. Số liệu đã đồng bộ theo checkpoint thật, không sửa theo trí nhớ.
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
| 8 | data ảnh extra nhánh mặt | 2026-11-15 | ✅ | — | `src/data/add_face_extra.py`: 3.904 ảnh cho lớp 7–9 |
| 9 | Define/Design rà soát lần 3 | 2026-11-15 | ✅ | — | đồng bộ docs theo thang 10 lớp |
| 10 | Triển khai EVAL + VISUALIZE + DEMO | 2026-11-15 | ⏳ | — | đặc tả thiết kế 3 module cuối |
| 11 | Plan công việc còn lại | 2026-11-15 | ✅ | — | `docs/plan_remaining.md` |
| 12 | Đồng bộ docs theo trạng thái | 2026-11-15 | ✅ | — | `scripts/check_pending_modules.py` + test |
| 13 | Bổ sung khối T — hyperparameter tuning | 2026-11-15 | ⏳ | — | 160 trial/nhánh, random search seed 42 |
| 14 | Web client React realtime | 2026-11-17 | ✅ | — | `web/` ONNX Runtime Web + MediaPipe; fix lỗi protobuf (export ONNX hợp lệ) + map 7 lớp model → 10 lớp UI qua `MODEL_TO_UI_INDEX` |
| 15 | Bảo toàn công việc chưa commit | 2026-12-04 | ✅ | `144d6df` | commit skill files + `src/evaluation/` + `src/fusion.py` + `configs/eval_config.yaml` + `plan_remaining.md` |
| 16 | **Tái cấu trúc project theo chuẩn skill** | 2026-12-04 | ✅ | — | gộp `docs/`+`tests/`+`configs` từ `main`; dọn file trùng lặp; `src/` chia 5 module; `Run/` → `results/runs/<ts>/`; `.gitignore` + docs viết lại theo số liệu thật |

## Decisions Log
| Ngày | Quyết định | Lựa chọn khác | Lý do |
|------|------------|---------------|-------|
| 2026-11-01 | 7 lớp mặt theo FER2013, tiếng mở rộng 10 lớp | 4 cảm xúc gọn / 8 cảm xúc | Khớp FER2013 + RAVDESS/CREMA-D/ASVP, đủ khó mà vẫn đạt accuracy khả thi. |
| 2026-11-01 | FER2013 (mặt) + RAVDESS/CREMA-D/ASVP-ESD (tiếng) | AffectNet + IEMOCAP | Nhẹ, dễ tải, license nghiên cứu, đủ làm MVP trên GPU lab. |
| 2026-11-01 | Late fusion gộp xác suất | Early fusion / chỉ làm mặt | Hai nhánh độc lập dễ train, dễ ablation, đúng yêu cầu đa mô hình. |
| 2026-11-01 | Local GPU + `report.html` offline | Realtime webcam + micro | Chấm bài không cần mạng, ít rủi ro latency, đúng chuẩn skill. |
| 2026-11-09 | ASVP-ESD lấy bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` | Hugging Face `EdwardLin2023/ASVP_ESD` | Script HF đã deprecated, bản Kaggle đủ và đọc được offline. |
| 2026-11-09 | Loại 4 nhãn ASVP (pleasure/pain/disappointment/breath) | Giữ đủ 13 nhãn | 4 nhãn không ánh xạ được vào thang 10 cảm xúc của đề tài. |
| 2026-11-09 | Đọc mel nhanh qua `audio_*_proc.csv` (cột `mel_path`) | Đọc WAV on-the-fly bằng librosa lúc train | Train nhanh hơn, không phụ thuộc librosa lúc train. |
| 2026-11-15 | Mở rộng nhánh mặt lên 10 lớp | Giữ nhánh mặt 7 lớp | Đồ án đa mô hình cần cả 2 nhánh cùng thang để fusion không cắt bỏ thông tin. |
| 2026-11-15 | Fusion gộp trực tiếp 10 lớp, căn theo `min` | Cắt cứng về 7 lớp chung | Căn theo `min` giữ nguyên 10 lớp, không mất lớp nào. |
| 2026-11-15 | Suy `num_classes` từ shape checkpoint thay vì hardcode | Hardcode 10 ở mọi nơi | Tương thích checkpoint 7 lớp cũ, tránh crash `load_state_dict`. |
| 2026-11-15 | Random search cho hyperparameter tuning | Grid search 6^6 ≈ 46.656 tổ hợp | 46.656 lần train không khả thi; random search 160 trial/nhánh cho kết quả gần bằng. |
| 2026-11-15 | Tune trên val, test chỉ dùng 1 lần cuối | Dùng test để chọn siêu tham số | Chọn cấu hình trên test là rò rỉ test set. |
| 2026-11-17 | Web client dùng ONNX Runtime Web + MediaPipe chạy client-side | Gọi API Python server | Không cần server, latency thấp, demo realtime mở được bằng 1 lệnh `npm run dev`. |
| 2026-11-17 | `web/` là bản authoritative của React app; gốc repo không giữ bản trùng lặp | Giữ cả 2 bản | Bản ở gốc thiếu `src/config/runtimeModel.ts` và dùng sai mean/std audio → build hỏng. |
| 2026-11-17 | Model 7 lớp map sang UI 10 lớp qua bảng `MODEL_TO_UI_INDEX` | Ném lỗi khi số lớp lệch | Giữ 3 lớp UI (contempt/boredom/excited) ở xác suất 0 thay vì crash. |
| 2026-12-04 | **Cấu trúc repo theo `templates/folder-structure.md`**: `src/{data,models,training,evaluation,demo}` + `configs/` + `results/runs/<ts>/` + `docs/` + `tests/`; `web/` giữ làm client | Giữ mọi script ở gốc repo | Skill yêu cầu mỗi module một thư mục, docs cập nhật theo code. |
| 2026-12-04 | **Tái dùng code đã có thay vì viết lại**: giữ cả `trainer.py` (chuẩn skill) và `trainer_legacy.py` (đã train thật), `metrics.py` (PyTorch) và `metrics_legacy.py` (NumPy) | Viết đè lên | Hai bộ khác kiểu API — trainer_legacy ghi log từng tham số, metrics_legacy dùng trong vòng train; xoá đi sẽ mất kết quả đã đạt. |
| 2026-12-04 | **`Run/` → `results/runs/<timestamp>/`** theo convention skill | Giữ `Run/` ở gốc | Skill quy định `results/runs/YYYYMMDD-HHMM/`; giữ `Run/` trong `.gitignore` để không commit trùng. |
| 2026-12-04 | **`main` bị loại, `test-demo` trở thành nhánh chính** | Giữ cả 2 nhánh song song | Nhánh `main` thiếu toàn bộ web client (88 file) và thiếu code đã train thật; đã gộp nội dung `main` vào `test-demo` rồi thay thế. |

## Risks & Mitigations
| Rủi ro | Khả năng | Tác động | Giảm thiểu | Phát hiện |
|--------|----------|----------|------------|-----------|
| Checkpoint hiện tại là **7 lớp**, thiết kế là **10 lớp** | Chắc chắn | Cao | Đồng bộ docs theo checkpoint thật; bước tiếp theo phải train lại 2 nhánh trên thang 10 lớp | `results/runs/*/results.json` → `num_classes` |
| FER2013 mất cân bằng (disgust 1,5% train) | Cao | Trung bình | Weighted cross-entropy + augment mặt, báo F1 macro | Phân bố lớp trong report |
| 3 lớp mới ít mẫu (mặt boredom 358, excited 600; tiếng excited 401) | Cao | Cao | Class weight + SpecAugment mạnh, đánh giá riêng F1 từng lớp mới | Confusion matrix |
| Ảnh extra khác domain FER2013 | Cao | Cao | Augment mạnh, kiểm tra confusion 7 lớp gốc không tụt | So sánh accuracy 7 lớp gốc trước/sau |
| `excited` ảnh mặt là proxy từ `happy` | Cao | Trung bình | Ghi rõ giới hạn trong báo cáo | Kiểm tra trực quan trong `results/eda/` |
| Leakage speaker ở nhánh tiếng | Trung bình | Cao | Split theo speaker seed 42, đã kiểm chứng giao rỗng | So sánh accuracy val/test |
| Fusion đánh giá bằng cặp **ghép giả lập** (ảnh mặt và âm thanh không cùng người) | Chắc chắn | Trung bình | Ghi rõ cảnh báo `PAIRING_NOTE` trong `metrics.json`; không claim là cặp thật | `metrics.json` → `notes` |
| Lệch mean/std giữa Python và web client | Trung bình | Cao | `web/src/config/runtimeModel.ts` là nguồn duy nhất cho web; giá trị export từ checkpoint đã train | So sánh `runtimeModel.ts` với `data_summary.json` |
| VRAM thiếu khi train 2 nhánh | Trung bình | Trung bình | Train riêng từng nhánh, mixed precision | Log GPU trong train |

## Open Questions
- [x] Link tải FER2013 và RAVDESS chính thức — đã chốt (xem `docs/data.md`).
- [ ] Train lại 2 nhánh trên thang 10 lớp — checkpoint hiện tại chỉ 7 lớp.
- [ ] Trọng số late fusion mặc định 0,5/0,5 hay học trên val (`tune_on_val: true`)?
- [ ] Ngưỡng pass cuối: Accuracy mặt 10 lớp ≥ 0,65 có cần điều chỉnh sau khi thêm 3 lớp mới ít mẫu không?
- [ ] Ảnh extra có làm giảm accuracy 7 lớp FER2013 gốc không — cần ablation so sánh.
- [ ] Có cần nhánh realtime webcam/micro ở milestone W5 (đã có ở `web/`) hay để Could?
- [ ] Viết `src/evaluation/visualize.py` + `visualize_html.py` sinh `report.html` từ `metrics.json` (bước 3 của `docs/plan_remaining.md`).
- [ ] Viết `src/demo/__main__.py` — demo 1 lệnh (bước 4 của `docs/plan_remaining.md`).

## Definition of Done (áp dụng mỗi module)
- [x] Đúng yêu cầu — cấu trúc theo `templates/folder-structure.md`
- [x] Code chạy end-to-end — `python -m src.models` / `python -m src.data` / `python -m src.training` OK
- [x] Tests pass — `pytest tests/unit`
- [x] Không có secrets / không có artifact lớn (`*.pt`, `params.csv`, `steps.csv` gitignore)
- [x] Code đã self-review — sửa toàn bộ import sau khi di chuyển
- [x] Có thể giải thích được — mọi quyết định trong Decisions Log
- [x] **Docs đã cập nhật theo code mới** — `progress_status.md`, `AI_Usage.md`, `README.md`, `docs/*.md`
- [ ] Đã committed (Conventional Commit)
