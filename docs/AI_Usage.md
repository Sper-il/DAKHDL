# AI Usage

> Hồ sơ trung thực về cách các công cụ AI được sử dụng trong project này.

## 1. Tools Used
| Vai trò | Tool / Model | Phiên bản | Khi nào |
|---------|--------------|-----------|---------|
| Code generation | Cursor + Agent | 2026-11 → 2026-12 | Scaffold thư mục, viết progress_status, README, docs, configs, module data/models/training/evaluation |
| Documentation | Cursor + Agent | 2026-11 → 2026-12 | Soạn Define 6 mục và Design 7 mục theo skill; đồng bộ docs sau mỗi thay đổi code |
| Debugging | Cursor + Agent | 2026-11 | Sửa `IndentationError` trong `face_cnn.py`; chẩn đoán lỗi ONNX `ERROR_CODE: 7` (protobuf parsing failed) |
| Research | Cursor + Agent | 2026-11 → 2026-12 | Đối chiếu FER2013 + RAVDESS/CREMA-D/ASVP-ESD + late fusion với yêu cầu đề tài |
| Review | Cursor + Agent | 2026-11 → 2026-12 | Review skill define/design trước khi áp vào đề tài; review lại toàn bộ import sau khi tái cấu trúc |
| Cross-check | Cursor + Agent | 2026-11-15 → 2026-12-04 | Đối chiếu code ↔ docs sau khi mở rộng nhánh mặt lên 10 lớp; sau khi tái cấu trúc repo; sau khi thu về thang 7 lớp; quét toàn bộ 19 file docs + README đối chiếu với code/checkpoint/config thật |
| Optimization & Sync | Antigravity | 2026-12-11 → 2026-12-12 | Nén trọng số ONNX (INT8/FP16), tối ưu `onnxruntime-web/wasm` + preload/Cache API `v2`, dọn code thừa 14 file, đồng bộ Web 7 lớp + Word + Slide 12 trang & đóng gói deploy Vercel |

## 2. Plain Purposes
- **Code generation** — scaffold khung project từ skill, viết file mẫu, viết module `data`/`models`/`training`/`evaluation`.
- **Documentation** — nháp Define, Design, README, architecture, api, data-flow.
- **Debugging** — sửa lỗi `IndentationError` trong `src/models/architectures.py`; chẩn đoán lỗi ONNX Runtime `ERROR_CODE: 7` (thiếu file `.onnx` hợp lệ khiến Vite SPA fallback trả `index.html`); viết `scripts/export_runs_to_onnx.py` để export model hợp lệ từ `.pt`.
- **Research** — đối chiếu FER2013 + RAVDESS + late fusion với yêu cầu đề tài; tra cứu cách đồng bộ thang nhãn giữa model Python và web client mà không làm hỏng `NaN`.
- **Review** — kiểm tra skill đủ Define/Design trước khi code.
- **Cross-check** — đọc trực tiếp `results/runs/*/results.json` và `data/splits/*.csv` để lấy số liệu thật, rồi sửa docs theo số liệu đó (không sửa theo trí nhớ).

## 3. Student Contributions
- Tự tìm nguồn ảnh cho 3 lớp mở rộng của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits — **đã bỏ khỏi thiết kế 2026-12-04**.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs, và chính giới hạn đó là lý do bỏ lớp.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.
- **Quyết định bỏ 3 lớp mở rộng, thu về thang 7 lớp** (2026-12-04) — checkpoint thực tế là 7 lớp, `excited` chỉ là proxy từ `happy`, web UI 10 lớp khiến 3 lớp luôn có xác suất 0. AI thực hiện việc cập nhật đồng bộ toàn bộ code + docs theo quyết định này.
- **Quyết định bỏ nhánh `main`, dùng `test-demo` làm nhánh chính** (2026-12-04) — nhánh `main` thiếu toàn bộ web client (88 file) và thiếu code đã train thật. AI thực hiện việc gộp nội dung `main` vào `test-demo` theo chuẩn skill.
- **Quyết định giữ `web/` làm bản authoritative của React app** (2026-11-17) — bản ở gốc repo thiếu `src/config/runtimeModel.ts` và dùng sai mean/std audio nên build hỏng.

## 4. Important AI-Generated Artifacts
| File | Nội dung | Prompt đã dùng (tóm tắt) |
|------|----------|--------------------------|
| `docs/progress_status.md` | Define 6 mục + Design 7 mục cho emotion-fusion; single source of truth | Scaffold từ lựa chọn thang cảm xúc, FER+RAVDESS, late fusion |
| `README.md` | README 10 mục cho đề tài | Viết từ progress_status đã duyệt |
| `docs/architecture.md` | Sơ đồ late fusion 2 nhánh | Vẽ từ Design đã chốt |
| `configs/*.yaml` | Config data/model/train/eval | Sinh từ shape 48×48 và mel 128×128 |
| `src/models/fusion.py` | `_align_probs` căn theo `min`; hỗ trợ **cả NumPy lẫn Torch** | Sửa để cả 2 nhánh cùng thang 7 lớp, giữ fallback checkpoint số lớp khác; sau tái cấu trúc: thêm nhánh Torch để test forward không lỗi kiểu |
| `src/models/architectures.py` | `FaceCNN` (ResNet-18 ảnh xám) + `AudioCNN` (CNN 4 khối) — nguồn sự thật cho checkpoint đã train | Giữ nguyên tên thuộc tính (`backbone`, `features`, `head`) để khớp `state_dict` trong `best.pt` |
| `src/evaluation/{metrics,data,__main__}.py` | Suy `num_classes` từ shape checkpoint; ghép cặp face/audio cho fusion | Tránh hardcode số lớp, tương thích checkpoint cũ |
| `src/evaluation/visualize.py` + `visualize_html.py` | Sinh PNG (confusion matrix, loss curve, F1 từng lớp, weight curve) + `report.html` offline 1 file | Bước 3 của `docs/plan_remaining.md` — HTML 100% offline, ảnh nhúng base64 |
| `src/demo/__main__.py` | CLI demo 1 lệnh: nạp checkpoint, suy `num_classes`, dự đoán, ghi `result.json` + `index.html` | Bước 4 của `docs/plan_remaining.md` — đo latency live, xuất JSON đúng schema API |
| `configs/model_config.yaml` | `fusion.method: geometric` (thay `weighted_average`) | `fuse_probs` chỉ nhận `arithmetic`/`geometric` — giá trị cũ sẽ raise `ValueError` |
| `src/evaluation/metrics_legacy.py` | Hàm metric thuần NumPy dùng trong vòng train | Tách khỏi `metrics.py` (bản PyTorch cho bước EVAL) để không mất tốc độ trong train loop |
| `src/training/trainer_legacy.py` | Vòng train giàu log: `train.log`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`, TensorBoard | Giữ nguyên vì đây là bộ code đã tạo ra checkpoint trong `results/runs/` |
| `web/src/config/runtimeModel.ts` | Nguồn duy nhất cho config runtime ONNX của web: `MODEL_NUM_CLASSES`, `UI_NUM_CLASSES`, `MODEL_TO_UI_INDEX`, mean/std | Tách hằng số khỏi engine để tránh lệch mean/std giữa face và audio; đổi `UI_NUM_CLASSES` 10 → 7 sau khi bỏ 3 lớp |
| `web/src/types/emotion.ts` | `EmotionKey`, `EMOTION_KEYS`, `EMOTION_INFO` — thang 7 lớp | Bỏ `contempt`/`boredom`/`excited` khỏi type, mảng và bảng thông tin |
| `scripts/export_runs_to_onnx.py` | Export `.pt` → ONNX hợp lệ (fold Conv+BatchNorm, không cần PyTorch ONNX runtime) | Chữa lỗi `ERROR_CODE: 7` — ONNX Runtime parse HTML do Vite SPA fallback; tích hợp gọi `optimize_onnx_models.py` |
| `scripts/optimize_onnx_models.py` | Nén trọng số ONNX thuần Python + NumPy (Face INT8 4x, Audio FP16 2x) | Giảm dung lượng tải trên web từ ~47 MB xuống ~13 MB mà giữ nguyên top-1 |
| `web/src/utils/onnxLoader.ts` | Khởi tạo ONNX Runtime Web thuần WASM (`onnxruntime-web/wasm`), Cache API `v2` & deduplicate fetch | Giảm WASM từ 29,5 MB (`jsep`) xuống 14,8 MB và JS từ 418 KB xuống 77 KB |
| `web/scripts/copy-wasm.mjs` | Hook `prebuild` tự copy WASM ONNX + MediaPipe từ `node_modules` sang `public/wasm/` | Cho phép Vercel tự build sạch từ GitHub mà không cần commit >100 MB file WASM |
| `tests/unit/test_model_shapes.py` | Test: fusion 7 lớp, fallback số lớp nhỏ hơn, NumPy↔Torch parity, forward 2 backbone (7 và 10 lớp) | Bổ sung test forward thật; thêm test NumPy path sau khi `fusion.py` hỗ trợ 2 backend |
| `tests/unit/test_pending_modules.py` + `scripts/check_pending_modules.py` | Cơ chế tự động bảo đảm file của module chưa triển khai luôn trống/placeholder | Yêu cầu AI đảm bảm các code của các bước chưa làm luôn trống; cập nhật danh sách sau khi `src/evaluation` có code thật |
| `docs/plan_remaining.md` | Plan 4 bước (1 Train+tuning · 2 Eval · 3 Visualize · 4 Demo) | Yêu cầu AI viết plan các bước chưa làm để giao cho thành viên |
| 19 file trong `docs/` | Đặc tả thiết kế + tài liệu kiến trúc | Yêu cầu AI đồng bộ docs theo số liệu thật, không để docs mô tả code không tồn tại |

## 5. Prompt Purpose (cho mỗi artifact)
- **`docs/progress_status.md`** — yêu cầu AI điền đủ Define/Design từ lựa chọn đã chốt, không bịa số liệu, mục chưa biết ghi TBD.
- **`README.md`** — yêu cầu AI viết 10 mục, đồng bộ metric với `docs/progress_status.md`.
- **`docs/`** — yêu cầu AI tách architecture, data-flow và api thành 3 file ngắn gọn.
- **`configs/`** — yêu cầu AI ghim shape, seed và đường dẫn đúng folder chuẩn.
- **Đợt đồng bộ 2026-11-15** — yêu cầu AI đọc số liệu thật từ `data/splits/*.csv` và `configs/`, đối chiếu từng câu trong docs.
- **Đợt tái cấu trúc 2026-12-04** — yêu cầu AI đọc toàn bộ project và `.cursor/skills/ai-fusion-workflow/`, dọn file trùng lặp, đưa repo về đúng `templates/folder-structure.md`, sửa mọi import sau khi di chuyển, chạy test, và cập nhật docs **theo số liệu thật** (đọc `results/runs/*/results.json` chứ không tin docs cũ).
- **Đợt thu về 7 lớp 2026-12-04** — yêu cầu AI bỏ 3 lớp mở rộng khỏi code Python + web client + config, xoá file không còn dùng, và cập nhật lại **toàn bộ 19 file docs** cho khớp, không hỏng đường dẫn.
- **Đợt rà soát & chẩn đoán nhánh tiếng 2026-12-04** — yêu cầu AI phân tích vì sao nhánh tiếng thiếu 5,2 điểm so với ngưỡng 0,70, rồi chọn hướng **hyperparameter tuning** thay vì nới ngưỡng. AI đọc trực tiếp `epochs.csv` / `params.csv` / `steps.csv` / `results.json` của run `20261117-063812`, kết luận nút thắt là **domain shift giữa 3 corpus** (ASVP 70,57 % / CREMA-D 59,26 % / RAVDESS 57,50 %), không phải overfit nặng hay lớp chết; đồng thời phát hiện và sửa: 3 nhóm config lệch checkpoint, bug `src/training/__main__.py` không truyền `input_size`, 2 quy ước Mel-spectrogram xung đột, và các claim "đã triển khai" sai cho khối hyperparameter tuning.
- **Đợt tối ưu nạp CNN, dọn code thừa, đồng bộ 7 lớp/Word/Slide & deploy Vercel 2026-12-11 – 2026-12-12** (`P-045` → `P-051`) — yêu cầu AI tăng tốc nạp CNN trên trình duyệt (nén INT8/FP16 + `onnxruntime-web/wasm` + `<link rel="preload">` + Cache API `v2`), dọn sạch 14 file có code thừa, đồng bộ Web UI đủ 7 lớp (`disgust`) + 14 mẫu demo, cập nhật 7 hạng mục lệch trong `MỤC LỤC TIỂU LUẬN.docx` theo `runs_metadata.json`, xuất bộ slide 12 trang chuẩn 16:9, đóng gói `prebuild` copy WASM và đẩy lên cả 2 nhánh GitHub (`them-chuc-nang-va-fix-loi`, `main`) sẵn sàng cho Vercel.
- **Đợt sắp xếp repo & đồng bộ audit 2026-12-12** (`P-052` → `P-053`, D-26) — yêu cầu AI đọc lại toàn bộ project, sắp xếp lại file, bỏ file không liên quan, và cập nhật lại toàn bộ file `.md` + audit (`MODEL_WORKFLOW.md`, `PROMPTING_LOG.md`, `PROMPTING_LOG.csv`) cho đúng hiện trạng. AI đã: phân loại 58 script thành **entrypoint còn dùng** vs **dùng-một-lần** (chuyển 25 file vào `scripts/oneoff/` kèm README), phát hiện + xoá 2 file chết và 1 file rỗng, gom asset demo về `src/demo/assets/`, phát hiện **2 bảng Markdown bị vỡ** và nhiều dòng mất ký tự đầu trong `progress_status.md`, và **bắt được 2 khẳng định sai** trong `docs/eda.md`/`docs/visualization.md` (nói script EDA "không còn trong repo" trong khi vẫn còn ở `notebooks/`). Verify bằng `pytest` (102 passed) + `check_pending_modules.py` + `rg` quét tham chiếu gãy.

## 6. Student Modifications
- Tự tìm nguồn ảnh cho 3 lớp mở rộng của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits — **đã bỏ 2026-12-04**.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs, và chính giới hạn đó là lý do bỏ lớp.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.
- Quyết định giữ cả hai bộ trainer/metrics (chuẩn skill và bản giàu tính năng đã train thật) thay vì để AI xoá bản nào đi.
- Quyết định bỏ nhánh `main`, dùng `test-demo` làm nhánh chính sau khi gộp nội dung.
- **Quyết định bỏ 3 lớp mở rộng (contempt, boredom, excited) và thu về thang 7 lớp** (2026-12-04).
- **Quyết định tối ưu nạp CNN bằng nén trọng số INT8/FP16 + `onnxruntime-web/wasm`, đồng bộ Web UI đủ 7 lớp (`disgust`) + 14 mẫu demo, và đẩy model nén kèm `prebuild` WASM lên cả 2 nhánh GitHub để deploy Vercel** (2026-12-12, D-25).
- **Quyết định giữ 28 script dùng-một-lần trong `scripts/oneoff/` thay vì xoá hẳn** (2026-12-12, D-26) — để tái lập được số liệu đã báo cáo trong Word/Slide, nhưng tách khỏi `scripts/` để không ai nhầm là entrypoint.

## 7. Validation Method
- [ ] Chạy code end-to-end trên môi trường sạch.
- [ ] So sánh output với baseline đã biết.
- [x] Viết unit/integration test mà không có thay đổi thì sẽ fail (test trong `tests/unit`, gồm forward thật 2 backbone ở 7 và 10 lớp, parity NumPy↔Torch của `fuse_probs`, và 20 test cho `visualize` + `demo`).
- [x] Chạy `python scripts/check_pending_modules.py` → exit 0 (0 file placeholder, mọi file đã triển khai có code thật).
- [x] Chạy `python -m src.models` / `python -m src.data --help` / `python -m src.training --help` → cả 3 CLI chạy được sau khi tái cấu trúc.
- [ ] Reproduce kết quả từ fresh clone + ghi lại command.
- [x] Sanity-check metric theo Definition of Done.
- [x] Đối chiếu docs với dữ liệu thật trong `results/runs/*/results.json`, `data/splits/*.csv` và `configs/*.yaml`.
- [x] **Đợt đồng bộ 2026-12-04 (lần 2)**: đọc trực tiếp `state_dict` của `best.pt` để xác minh **chỉ có 2 model** (không `part_head.*` / `tone_head.*`), đọc `ckpt["cfg"]["model"]` để đối chiếu `input_size`/`dropout`, đọc `data_summary.json` để xác minh số lượng mẫu thật, đọc source của từng hàm để đối chiếu tên hàm/key JSON/tham số CLI — rồi sửa 19 file docs + README theo kết quả đó.
- [x] **Đợt tối ưu & đồng bộ 2026-12-11 – 2026-12-12 (D-25)**: benchmark trực tiếp `onnxruntime-web/wasm` (FaceCNN INT8 khớp 6/6 nhãn top-1 mẫu demo, AudioCNN FP16 diff `< 0,001`), kiểm tra `check_pending_modules.py` (36/36), `pytest` (51 passed / 3 skipped), `tsc --noEmit` (0 lỗi), `npm --prefix web run build` (`prebuild` + `vite build`, 2,77s), probe Vite dev server HTTP 200 đủ 5/5 endpoint ONNX/WASM, và kiểm tra toàn vẹn ZIP/XML của `MỤC LỤC TIỂU LUẬN.docx`.
- [x] **Đợt sắp xếp repo 2026-12-12 (D-26)**: chạy `check_pending_modules.py` (36/36) và `pytest tests/unit` (**102 passed / 3 skipped**) **trước và sau** khi dọn để chứng minh 0 hồi quy; dùng `rg` quét toàn repo xác nhận 0 tham chiếu gãy sau khi di chuyển file; kiểm tra `Test-Path` xác nhận file thật đã tồn tại ở đường dẫn mới; quét `^\|\|` phát hiện bảng Markdown bị gộp dòng trong `progress_status.md`.
