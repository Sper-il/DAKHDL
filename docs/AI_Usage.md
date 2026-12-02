# AI Usage

> Hồ sơ trung thực về cách các công cụ AI được sử dụng trong project này.

## 1. Tools Used
| Vai trò | Tool / Model | Phiên bản | Khi nào |
|---------|--------------|-----------|---------|
| Code generation | Cursor + Agent | 2026-11 | Scaffold thư mục, viết progress_status, README, docs, configs |
| Documentation | Cursor + Agent | 2026-11 | Soạn Define 6 mục và Design 7 mục theo skill |
| Review | Cursor + Agent | 2026-11 | Review skill define/design trước khi áp vào đề tài |
| Cross-check | Cursor + Agent | 2026-11-15 | Đối chiếu code ↔ docs sau khi mở rộng nhánh mặt lên 10 lớp |

## 2. Plain Purposes
- **Code generation** — scaffold khung project từ skill, viết file mẫu.
- **Documentation** — nháp Define, Design, README, architecture.
- **Debugging** — sửa lỗi IndentationError trong `face_cnn.py` do chỉnh sửa cùng lúc thêm test forward.
- **Research** — đối chiếu FER2013 + RAVDESS + late fusion với yêu cầu đề tài.
- **Review** — kiểm tra skill đủ Define/Design trước khi code.
- **Cross-check** — đọc trực tiếp `data/splits/*.csv` để lấy số liệu thật, rồi sửa docs theo số liệu đó (không sửa theo trí nhớ).

## 3. Student Modifications
- Tự tìm nguồn ảnh cho 3 lớp mới của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs và Open Questions.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.
- **Quyết định xây lại EVAL/VISUALIZE/DEMO** (2026-11-15) để khớp thang 10 lớp — đây là quyết định của sinh viên, AI thực hiện việc xác định đặc tả thiết kế và cập nhật docs cho khớp.

## 4. Important AI-Generated Artifacts
| File | Nội dung | Prompt đã dùng (tóm tắt) |
|------|----------|--------------------------|
| `docs/progress_status.md` | Define 6 mục + Design 7 mục cho emotion-fusion | Scaffold từ lựa chọn thang cảm xúc, FER+RAVDESS, late fusion |
| `README.md` | README 10 mục cho đề tài | Viết từ progress_status đã duyệt |
| `docs/architecture.md` | Sơ đồ late fusion 2 nhánh | Vẽ từ Design đã chốt |
| `configs/*.yaml` | Config data/model/train/eval | Sinh từ shape 48x48 và mel 128x128 |
| `src/models/fusion.py` | `_align_probs` căn theo `min` + docstring 10 lớp | Sửa để cả 2 nhánh cùng thang 10 lớp, giữ fallback ckpt 7 lớp |
| `src/demo/__main__.py`, `src/evaluation/__main__.py` | Suy `num_classes` từ shape checkpoint | Tránh hardcode số lớp, tương thích checkpoint cũ |
| `tests/unit/test_model_shapes.py` | 5 test: fusion 10 lớp, fallback 7 lớp, forward 2 backbone | Bổ sung test forward thật cho `FaceCNN`/`AudioCNN` (trước đó chỉ test fusion) |
| 10 file docs khác | Đồng bộ theo số liệu thật từ `data/splits/*.csv` | Yêu cầu AI quét thay đổi code → map sang docs bắt buộc cập nhật |
| `docs/{evaluation,visualization,demo}.md` | Đánh dấu CHƯA LÀM + giữ đặc tả thiết kế | Yêu cầu AI cập nhật docs sau khi xoá code, không để docs mô tả code không tồn tại |
| `docs/plan_remaining.md` | Plan 4 bước (1 Train+tuning · 2 Eval · 3 Visualize · 4 Demo); mỗi bước con ghi làm file gì · chức năng · làm thêm sau; kèm bảng files cần viết, phân công 4 người, timeline 6 ngày, DoD | Yêu cầu AI viết plan các bước chưa làm để giao cho thành viên, theo format từng bước cụ thể + rút gọn lại thành 4 bước dễ hiểu |
| `scripts/check_pending_modules.py` + `tests/unit/test_pending_modules.py` | Cơ chế tự động bảo đảm file của module chưa triển khai luôn trống/placeholder; chặn file rỗng tưởng đã làm xong, chặn import tới module chưa làm | Yêu cầu AI đảm bảo các code của các bước chưa làm luôn trống |
| `docs/{evaluation,visualization,demo}.md` | Đặc tả thiết kế cho 3 module chưa triển khai | Yêu cầu AI viết đặc tả thiết kế chi tiết để thành viên triển khai theo, không để docs mô tả code không tồn tại |
| `notebooks/train_{face,audio}_colab.ipynb` | 2 notebook train Colab (31 cell mỗi file) — cài thư viện → GPU check → cấu hình → clone + Drive → chuẩn bị data → kiểm tra split → train → eval → report.html → biểu đồ → lưu Drive → tải về máy → test inference | Yêu cầu AI viết notebook đúng quy trình train trong skill, không lỗi khi đẩy lên Colab T4 |
| `scripts/build_tuning_notebooks.py` | Sinh 2 notebook tuning từ template trong script (không viết tay `.ipynb`) để không lệch với code repo | Yêu cầu AI đảm bảo notebook luôn khớp CLI/config trong repo → sinh từ script |
| `src/training/trainer.py` (viết lại) | AMP dùng `torch.amp.*` (bỏ `torch.cuda.amp.*` deprecated), chỉ tạo `GradScaler` khi có CUDA, `set_seed()`, `resume_from()`, checkpoint ghi atomic, `metrics.json` + `plots/loss_curve.png` mỗi epoch | Yêu cầu AI bảo đảm không lỗi trên Colab T4 + đúng chuẩn skill (logs.txt, resume, artifact) |
| `src/evaluation/{__main__,visualize,visualize_html}.py` | Eval đọc target từ config, suy `num_classes` từ checkpoint, đo latency + throughput, error analysis; `report.html` offline 100% đủ 6 nhóm nội dung | Yêu cầu AI triển khai EVAL + VISUALIZE theo đúng `modules/evaluation.md` + `modules/visualization.md` của skill |
| `scripts/check_notebooks.py` + `check_tuning_notebooks_exec.py` + `check_e2e_both.py` | Kiểm tra tự động: JSON + syntax mọi code cell; mô phỏng chạy từng ô với mock `google.colab`; e2e thật train → eval → report.html cho cả 2 nhánh | Yêu cầu AI bảo đảm "không được có lỗi nào xảy ra khi đẩy lên Colab" → cần script tự kiểm tra trước khi giao |
| `src/training/tuner.py` | Random search: 5 siêu tham số × 5 giá trị, 20 epoch/trial, chọn theo `val_f1_macro`; `trials.csv` ghi sau mỗi trial → `--resume-trials` an toàn khi Colab bị kill | Yêu cầu AI tìm siêu tham số theo đề tài (5 HP × 5 giá trị, 20 epoch) rồi lấy cấu hình tốt nhất để train |
| `src/training/baseline.py` | Chế độ `baseline` (cấu hình mặc định) + `final` (đè siêu tham số từ `best_config.json`), 40 epoch / patience 10 | Yêu cầu AI có baseline và train final bằng cấu hình tốt nhất |
| `src/training/variant_search.py` | Chạy 5 (mặt) / 4 (tiếng) variant × 5 epoch với cấu hình thắng → `best_variant.json` | Yêu cầu AI tìm ra **model** tốt nhất, không chỉ siêu tham số tốt nhất |
| `src/evaluation/tuning_report.py` | 7 biểu đồ quan sát quá trình tuning + `tuning_report.html` offline 100% | Yêu cầu AI thêm biểu đồ để quan sát quá trình train |
| `notebooks/tune_{face,audio}_colab.ipynb` | 2 notebook Colab: tải `data.7z` từ Drive (`gdown`) → baseline → tuning → báo cáo → so sánh variant → train final → eval → biểu đồ → lưu Drive | Yêu cầu AI lấy data từ link Drive người dùng cung cấp và chạy trọn quy trình trên T4 |
| `scripts/build_tuning_notebooks.py` + `check_tuning_notebooks_exec.py` | Sinh + kiểm tra thực thi 2 notebook tuning (mock Colab, subset nhỏ) | Yêu cầu AI bảo đảm notebook không lỗi runtime |
| `scripts/build_data_archive.py` | Đóng gói `data.7z` từ bộ HQ local (data/splits + data/processed) để upload lên Drive cho Colab | Yêu cầu AI đóng gói dữ liệu đúng cấu trúc mà notebook mong đợi, loại trừ cache mel |
| `scripts/check_colab_perf_cell.py` + `check_colab_data_cell.py` | Kiểm tra nhanh ô "Tối ưu công suất" + ô "Tải data" (không train, không tải 4 GB) | Yêu cầu AI có kiểm tra nhanh trước khi đẩy lên Colab, không phải đợi script train 60 phút |
| `docs/{spec_tuning,training}.md` | Đặc tả quy trình baseline → tuning → final + hướng dẫn chạy từng lệnh | Yêu cầu AI cập nhật docs theo code mới |
| `docs/{colab_notebook,colab_t4,evaluation,visualization,training}.md` | Hướng dẫn dùng notebook, tối ưu Colab T4, cập nhật docs theo code mới | Yêu cầu AI cập nhật docs trong cùng commit (rule skill: code xong ≠ module xong) |

## 5. Prompt Purpose (cho mỗi artifact)
- **`docs/progress_status.md`** — yêu cầu AI điền đủ Define/Design từ 4 lựa chọn đã chốt, không bịa số liệu, mục chưa biết ghi TBD.
- **`README.md`** — yêu cầu AI viết 10 mục, đồng bộ metric với `docs/progress_status.md`.
- **`docs/`** — yêu cầu AI tách architecture, data-flow và api thành 3 file ngắn gọn.
- **`configs/`** — yêu cầu AI ghim shape, seed và đường dẫn đúng folder chuẩn.
- **Đợt đồng bộ 2026-11-15** — yêu cầu AI đọc số liệu thật từ `data/splits/*.csv` và `configs/`, đối chiếu từng câu trong docs, sửa các chỗ còn nói "7 lớp" thành "10 lớp".

## 6. Student Modifications
- Tự tìm nguồn ảnh cho 3 lớp mới của nhánh mặt (AffectNet, Student Engagement) và viết `src/data/add_face_extra.py` để gộp vào splits.
- Chọn dùng ảnh `happy` từ AffectNet làm proxy cho `excited` — đã ghi rõ giới hạn này trong docs và Open Questions.
- Bổ sung rule vào skill `ai-fusion-workflow`: module chỉ xong khi docs đã cập nhật theo code.

## 7. Validation Method
- [ ] Chạy code end-to-end trên môi trường sạch.
- [ ] So sánh output với baseline đã biết.
- [x] Viết unit/integration test mà không có thay đổi thì sẽ fail (7/7 test trong `tests/unit`, gồm forward thật 2 backbone).
- [ ] Reproduce kết quả từ fresh clone + ghi lại command.
- [x] Sanity-check metric theo Definition of Done.
- [x] Đối chiếu docs với dữ liệu thật trong `data/splits/*.csv` và `configs/*.yaml` (đợt 2026-11-15).
