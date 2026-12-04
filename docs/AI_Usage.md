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
| Cross-check | Cursor + Agent | 2026-11-15 → 2026-12-04 | Đối chiếu code ↔ docs sau khi mở rộng nhánh mặt lên 10 lớp; sau khi tái cấu trúc repo |

## 2. Plain Purposes
- **Code generation** — scaffold khung project từ skill, viết file mẫu, viết module `data`/`models`/`training`/`evaluation`.
- **Documentation** — nháp Define, Design, README, architecture, api, data-flow.
- **Debugging** — sửa lỗi `IndentationError` trong `face_cnn.py`; chẩn đoán lỗi ONNX Runtime `ERROR_CODE: 7` (thiếu file `.onnx` hợp lệ khiến Vite SPA fallback trả `index.html`); viết `web/scripts/export_runs_to_onnx.py` để export model hợp lệ từ `.pt`.
- **Research** — đối chiếu FER2013 + RAVDESS + late fusion với yêu cầu đề tài; tra cứu cách map model 7 lớp sang UI 10 lớp mà không làm hỏng `NaN`.
- **Review** — kiểm tra skill đủ Define/Design trước khi code.
- **Cross-check** — đọc trực tiếp `results/runs/*/results.json` và `data/splits/*.csv` để lấy số liệu thật, rồi sửa docs theo số liệu đó (không sửa theo trí nhớ).

## 3. Student Contributions
- Tự tìm nguồn ảnh cho 3 lớp mới của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs và Open Questions.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.
- **Quyết định xây lại EVAL/VISUALIZE/DEMO** (2026-11-15) để khớp thang 10 lớp — đây là quyết định của sinh viên, AI thực hiện việc xác định đặc tả thiết kế và cập nhật docs cho khớp.
- **Quyết định bỏ nhánh `main`, dùng `test-demo` làm nhánh chính** (2026-12-04) — nhánh `main` thiếu toàn bộ web client (88 file) và thiếu code đã train thật. AI thực hiện việc gộp nội dung `main` vào `test-demo` theo chuẩn skill.
- **Quyết định giữ `web/` làm bản authoritative của React app** (2026-11-17) — bản ở gốc repo thiếu `src/config/runtimeModel.ts` và dùng sai mean/std audio nên build hỏng.

## 4. Important AI-Generated Artifacts
| File | Nội dung | Prompt đã dùng (tóm tắt) |
|------|----------|--------------------------|
| `docs/progress_status.md` | Define 6 mục + Design 7 mục cho emotion-fusion; single source of truth | Scaffold từ lựa chọn thang cảm xúc, FER+RAVDESS, late fusion |
| `README.md` | README 10 mục cho đề tài | Viết từ progress_status đã duyệt |
| `docs/architecture.md` | Sơ đồ late fusion 2 nhánh | Vẽ từ Design đã chốt |
| `configs/*.yaml` | Config data/model/train/eval | Sinh từ shape 48×48 và mel 128×128 |
| `src/models/fusion.py` | `_align_probs` căn theo `min`; hỗ trợ **cả NumPy lẫn Torch** | Sửa để cả 2 nhánh cùng thang 10 lớp, giữ fallback ckpt 7 lớp; sau tái cấu trúc: thêm nhánh Torch để test forward không lỗi kiểu |
| `src/models/architectures.py` | `FaceCNN` (ResNet-18 ảnh xám) + `AudioCNN` (CNN 4 khối) — nguồn sự thật cho checkpoint đã train | Giữ nguyên tên thuộc tính (`backbone`, `features`, `head`) để khớp `state_dict` trong `best.pt` |
| `src/evaluation/{metrics,data,__main__}.py` | Suy `num_classes` từ shape checkpoint; ghép cặp face/audio cho fusion | Tránh hardcode số lớp, tương thích checkpoint cũ |
| `src/evaluation/metrics_legacy.py` | Hàm metric thuần NumPy dùng trong vòng train | Tách khỏi `metrics.py` (bản PyTorch cho bước EVAL) để không mất tốc độ trong train loop |
| `src/training/trainer_legacy.py` | Vòng train giàu log: `train.log`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`, TensorBoard | Giữ nguyên vì đây là bộ code đã tạo ra checkpoint trong `results/runs/` |
| `web/src/config/runtimeModel.ts` | Nguồn duy nhất cho config runtime ONNX của web: `MODEL_NUM_CLASSES`, `UI_NUM_CLASSES`, `MODEL_TO_UI_INDEX`, mean/std | Tách hằng số khỏi engine để tránh lệch mean/std giữa face và audio |
| `web/scripts/export_runs_to_onnx.py` | Export `.pt` → ONNX hợp lệ (fold Conv+BatchNorm, không cần PyTorch ONNX runtime) | Chữa lỗi `ERROR_CODE: 7` — ONNX Runtime parse HTML do Vite SPA fallback |
| `tests/unit/test_model_shapes.py` | 10 test: fusion 10 lớp, fallback 7 lớp, NumPy↔Torch parity, forward 2 backbone (7 và 10 lớp) | Bổ sung test forward thật; thêm test NumPy path sau khi `fusion.py` hỗ trợ 2 backend |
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

## 6. Student Modifications
- Tự tìm nguồn ảnh cho 3 lớp mới của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs và Open Questions.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.
- Quyết định giữ cả hai bộ trainer/metrics (chuẩn skill và bản giàu tính năng đã train thật) thay vì để AI xoá bản nào đi.
- Quyết định bỏ nhánh `main`, dùng `test-demo` làm nhánh chính sau khi gộp nội dung.

## 7. Validation Method
- [ ] Chạy code end-to-end trên môi trường sạch.
- [ ] So sánh output với baseline đã biết.
- [x] Viết unit/integration test mà không có thay đổi thì sẽ fail (22/22 test trong `tests/unit`, gồm forward thật 2 backbone ở 7 và 10 lớp, parity NumPy↔Torch của `fuse_probs`).
- [x] Chạy `python scripts/check_pending_modules.py` → exit 0 (4 file placeholder, 20 file có code thật).
- [x] Chạy `python -m src.models` / `python -m src.data --help` / `python -m src.training --help` → cả 3 CLI chạy được sau khi tái cấu trúc.
- [ ] Reproduce kết quả từ fresh clone + ghi lại command.
- [x] Sanity-check metric theo Definition of Done.
- [x] Đối chiếu docs với dữ liệu thật trong `results/runs/*/results.json`, `data/splits/*.csv` và `configs/*.yaml`.
