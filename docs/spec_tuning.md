# Đặc tả: Baseline + Tuning (4 siêu tham số × 4 giá trị, 15 epoch) + Train 60 epoch

> Bản nháp để bạn duyệt trước khi code. Sửa trực tiếp file này nếu cần đổi.

## 0. Thay đổi 2026-12-08 (theo yêu cầu mới)

| Mục | Cũ | Mới |
|---|---|---|
| Số siêu tham số | 5 | **4** |
| Số giá trị / siêu tham số | 5 | **4** |
| Tổ hợp | 5⁵ = 3.125 | **4⁴ = 256** |
| Cách tìm | random search | **grid search — thử HẾT 256 tổ hợp, không random** (deterministic) |
| Epoch / trial | 20 | **15** |
| Epoch train final | 40 (patience 10) | **60 (patience 15)** |

- Mặt: bỏ `class_weight_power`, giữ `learning_rate, weight_decay, dropout, label_smoothing`.
- Tiếng: bỏ `label_smoothing`, giữ `learning_rate, weight_decay, dropout, spec_augment_prob`.
- Giá trị LR bỏ `1e-2` (quá lớn → thường diverge với Adam), dropout bỏ `0.5` (head đã có Dropout 0.35/0.45 → dễ underfit).
- Baseline giữ nguyên 40 epoch (mốc so sánh).
- Chi tiết thực thi: `docs/decisions.md` **D-24**.

## 1. Yêu cầu của bạn (đã chốt)

| # | Yêu cầu | Cách tôi hiểu |
|---|---|---|
| 1 | **Có baseline** | Train 1 lần với config mặc định (LR 3e-4, WD 1e-4, BS 64/32, dropout 0.3) → đây là mốc so sánh |
| 2 | **Tuning 4 siêu tham số × 4 giá trị = 15 epoch** | Mỗi siêu tham số có 4 giá trị. Tổng 4⁴ = 256 tổ hợp → **grid search, thử hết**. **15 epoch** cho mỗi trial |
| 3 | **Tìm cấu hình tốt nhất + model tốt nhất** | Chọn theo `val_f1_macro`. Train lại model tốt nhất với cấu hình thắng |
| 4 | **Thêm biểu đồ quan sát quá trình train** | Loss curve, F1/acc curve, confusion matrix, so sánh các trial, learning rate |
| 5 | **Train 60 epoch, dừng nếu 15 epoch không cải thiện** | `epochs=60`, `patience=15` (early stop theo `val_f1_macro`) |
| 6 | **Data lấy từ Drive link bạn gửi** | `https://drive.google.com/file/d/1KjE-KHDtUyUiZhSKDv-ULnTWt72LVxCo/view` → dùng `gdown` |

## 2. Kiến trúc đề xuất

```
src/training/tuner.py        # grid search: chạy N trial, ghi trials.csv
src/training/baseline.py     # train 1 lần với config mặc định
src/evaluation/tuning_report.py  # render báo cáo tuning (HTML + biểu đồ)
notebooks/tune_colab.ipynb   # notebook chạy toàn bộ trên Colab T4
```

### 2.1. 4 siêu tham số × 4 giá trị

**Mặt:**

| # | Siêu tham số | 4 giá trị | Ghi chú |
|---|---|---|---|
| 1 | `learning_rate` | `1e-4, 3e-4, 1e-3, 3e-3` | bỏ `1e-2` (diverge) |
| 2 | `weight_decay` | `1e-5, 1e-4, 5e-4, 1e-3` | |
| 3 | `dropout` | `0.0, 0.1, 0.2, 0.35` | `0.35` = giá trị checkpoint |
| 4 | `label_smoothing` | `0.0, 0.05, 0.1, 0.2` | |

**Tiếng:**

| # | Siêu tham số | 4 giá trị | Ghi chú |
|---|---|---|---|
| 1 | `learning_rate` | `1e-4, 3e-4, 1e-3, 3e-3` | bỏ `1e-2` (diverge) |
| 2 | `weight_decay` | `1e-5, 1e-4, 5e-4, 1e-3` | |
| 3 | `dropout` | `0.0, 0.1, 0.2, 0.45` | `0.45` = giá trị checkpoint |
| 4 | `spec_augment_prob` | `0.0, 0.1, 0.3, 0.5` | |

> `batch_size` **không** đưa vào tuning space (nó ảnh hưởng tốc độ nhiều hơn chất lượng, và trên Colab T4 phải cố định theo VRAM). Giữ `64` (mặt) / `32` (tiếng).
> `class_weight_power` (mặt) và `label_smoothing` (tiếng) đã bị bỏ khỏi space nhưng **code vẫn hỗ trợ** — chỉ không được tìm trong lượt tuning này.

### 2.2. Số trial

| | Tổ hợp lý thuyết | Số trial thực thi | Cách tìm |
|---|---|---|---|
| Mặt | 4⁴ = **256** | **256** (thử hết) | grid search (`itertools.product`) |
| Tiếng | 4⁴ = **256** | **256** (thử hết) | grid search (`itertools.product`) |

> **Grid search, không random** — mỗi tổ hợp có 1 giá trị, không trùng lặp, **deterministic** (chạy lại ra cùng tập hợp). Mỗi trial **15 epoch**.
>
> ⚠️ **Về thời gian:** 256 trial × 15 epoch trên T4 là **nhiều giờ/ngày** mỗi nhánh. Nếu Colab bị ngắt → **chạy lại ô TUNING**, trial đã xong bị bỏ qua (`--resume-trials`). Muốn xem kết quả sớm: đặt `SEARCH = "random"`, `N_TRIALS = 8`. Chạy 2 nhánh song song bằng 2 notebook.

### 2.3. Model variant trong tuning

Để tuning không tốn thêm thời gian, **mỗi nhánh dùng 1 variant cố định** trong tuning space:

- Mặt: `resnet18_gray` (pretrained) — model đã train, giữ nguyên sau tuning
- Tiếng: `cnn_mel_4blocks` (VGG-style 4 khối, nhẹ, nhanh)

> **2026-12-07:** đã xoá 5 file model phụ → không còn variant khác để so sánh. Bước "thử thêm các variant khác" bị **bỏ**; tuning chỉ tối ưu siêu tham số trên 2 model đã train.

## 3. Những gì cần thêm vào code — trạng thái sau khi gộp `origin/main` (2026-12-04)

> **Cập nhật 2026-12-04 (xem `docs/decisions.md` D-21):** toàn bộ code khối T **đã có** trong repo. Cột "Trạng thái" bên dưới phản ánh hiện trạng thực tế.

| # | Hạng mục | File | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | `label_smoothing` | `src/training/trainer.py` | ✅ Đã có | CrossEntropyLoss(..., label_smoothing=X) |
| 2 | `class_weight_power` | `src/training/trainer.py` | ✅ Đã có | Trọng số lớp = `(1/count)^power`, power=0 → không dùng |
| 3 | `spec_augment_prob` | `src/data/audio_transforms.py` | ✅ Đã có | `SpecAugment(p=prob)` |
| 4 | `dropout` theo variant | `src/training/tuner.py` | ✅ Đã có | Truyền vào `build_model(dropout=...)` |
| 5 | `tuner.py` | `src/training/tuner.py` | ✅ Đã có | Random search + `trials.csv` + `--resume-trials` |
| 6 | `baseline.py` | `src/training/baseline.py` | ✅ Đã có | Chế độ `baseline` / `final` (đọc `best_config.json`) |
| 7 | Biểu đồ tuning | `src/evaluation/tuning_report.py` | ✅ Đã có | 6 nhóm biểu đồ + HTML report |
| 8 | Notebook tuning | `notebooks/tune_*.ipynb` | ✅ Đã có | Chạy baseline → tuning → train final trên Colab |
| 9 | Hỗ trợ `variant` | `src/models/architecture.py` | ✅ Đã có | `build_model(kind, variant=...)` + `FACE_VARIANTS`/`AUDIO_VARIANTS` |
| 10 | Không gian tìm kiếm | `configs/tuning_space.yaml` | ✅ Đã có | **4 siêu tham số × 4 giá trị** (256 tổ hợp), grid search |
| 11 | Subcommand `tune` | `src/training/__main__.py` | ⏳ Chưa có | Dùng `python -m src.training.tuner` |
| 12 | **Chạy train thật** | — | ⏳ Chưa chạy | Cần GPU + dữ liệu đầy đủ (`data/` bị gitignore, đang ở máy khác) |

## 4. Biểu đồ quan sát quá trình train (yêu cầu #4)

Sinh trong `results/tuning/<branch>/plots/`:

| # | Biểu đồ | Nội dung |
|---|---|---|
| 1 | `baseline_loss_curve.png` | Loss train/val theo epoch (40 epoch) |
| 2 | `baseline_metrics_curve.png` | Val accuracy + val F1-macro theo epoch |
| 3 | `baseline_confusion.png` | Confusion matrix 10×10 |
| 4 | `trial_f1_scatter.png` | Mỗi trial là 1 điểm (x = trial id, y = val F1-macro), tô đậm điểm thắng |
| 5 | `trial_f1_histogram.png` | Phân bố val F1-macro của các trial |
| 6 | `hp_importance.png` | Tầm quan trọng từng siêu tham số (theo độ tương quan với F1) |
| 7 | `hp_effect.png` | Boxplot F1 theo từng giá trị của mỗi siêu tham số (5 nhóm) |
| 8 | `best_trial_curves.png` | Loss + F1 của trial thắng, overlay baseline để so sánh |
| 9 | `final_train_curve.png` | Train 40 epoch của model tốt nhất (loss + F1 + LR) |
| 10 | `final_confusion.png` | Confusion matrix của model tốt nhất trên test |

> Biểu đồ 4–7 là phần **quan sát quá trình tuning** — giúp thấy siêu tham số nào ảnh hưởng mạnh nhất.

## 5. Quy trình chạy trên Colab (baseline → tuning → train final)

```
Ô 0  Setup (pip, GPU check)
Ô 1  CẤU HÌNH: BRANCH, VARIANT, TRIALS, EPOCHS_TRIAL=20, EPOCHS_FINAL=40, PATIENCE=10
Ô 2  Tải data từ Drive link (gdown) → giải nén 7z → copy vào data/
Ô 3  Kiểm tra data (số mẫu/lớp, leak speaker)
Ô 4  BASELINE: train 40 epoch, patience 10 → best.pt + biểu đồ
Ô 5  TUNING: grid search 256 tổ hợp (4 HP × 4 giá trị) × 15 epoch → trials.csv + biểu đồ
Ô 6  Báo cáo tuning: đọc trials.csv → 6 biểu đồ + bảng top-10
Ô 7  Chọn model tốt nhất (cấu hình thắng + so sánh variant)
Ô 8  TRAIN FINAL: 40 epoch, patience 10 với cấu hình thắng → best.pt
Ô 9  EVAL val/test → metrics.json + confusion + error analysis
Ô 10 report.html (offline 100%)
Ô 11 Biểu đồ tổng hợp (loss curve 40 epoch, so sánh baseline vs final)
Ô 12 Lưu Drive + tải về máy (checkpoint + trials.csv + report.html + PNG)
```

## 6. Định dạng `trials.csv`

```
trial_id,variant,learning_rate,weight_decay,dropout,label_smoothing,
class_weight_power,spec_augment_prob,batch_size,epochs,
val_f1_macro,val_acc,val_loss,train_time_s,best_epoch,status,error
```

Ghi ngay sau mỗi trial → nếu Colab ngắt giữa chừng vẫn còn kết quả tuning.

## 7. Tiêu chí chọn

| Trường hợp | Quy tắc |
|---|---|
| Chọn cấu hình | `val_f1_macro` cao nhất (không dùng test) |
| Chọn model | So sánh variant (5 epoch mỗi variant) theo `val_f1_macro` — hiện chỉ 1 variant/nhánh |
| Train final | Cấu hình thắng + variant thắng, 40 epoch, patience 10 |
| Báo cáo | Bảng: baseline vs tuned vs final — accuracy, F1-macro, F1/lớp |

## 8. Xử lý dữ liệu từ Drive

```python
# gdown tải file 7z
!pip install -q gdown
import gdown
gdown.download(id="1KjE-KHDtUyUiZhSKDv-ULnTWt72LVxCo", output="data/data.7z")
# giải nén (cần 7z trên Colab)
!apt-get install -y p7zip-full
!7z x data/data.7z -o/content/DAKHDL -y
```

> ⚠️ Cần xác nhận: file 7z chứa `data/processed/` + `data/splits/` hay chứa toàn bộ `data/`? Tôi sẽ viết code tự dò cấu trúc sau khi giải nén (kiểm tra `data/processed/face_10k` + `data/splits/face_hq_train.csv` tồn tại).

## 9. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Colab hết quota GPU giữa tuning | `trials.csv` ghi sau mỗi trial → resume được (tôi thêm `--resume-trials`) |
| Tuning chạy > 1 ngày | Giảm `TRIALS`; chạy 2 nhánh song song 2 notebook |
| Wav2Vec2 OOM trên T4 | Không đưa Wav2Vec2 vào tuning space (chỉ CNN+Mel); test riêng sau |
| Data 7z giải nén lâu | ~27 GB → ~10–20 phút; có `--keep-archive` để giữ file 7z |

## 10. Quyết định đã chốt (2026-12-02)

| # | Câu hỏi | Quyết định |
|---|---|---|
| 1 | Số trial mỗi nhánh? | **30 trial mặt / 20 trial tiếng** |
| 2 | Variant nào cho tuning? | Cố định `resnet18_gray` (mặt), `cnn_mel_4blocks` (tiếng) |
| 3 | Có thêm bước so sánh variant sau tuning? | **Không** — đã xoá model phụ (2026-12-07), chỉ còn 1 variant/nhánh |
| 4 | Baseline dùng cấu hình nào? | Config mặc định (LR 3e-4, WD 1e-4, dropout 0.3, BS 64/32) |
| 5 | Baseline chạy bao nhiêu epoch? | **40 epoch, patience 10** — cùng cấu hình với train final để so sánh công bằng |
| 6 | Tuning train trên subset nhỏ hay full 70k? | **Full 70k** (đúng đề tài), trừ khi thời gian không cho phép |
| 7 | Báo cáo tuning ra file gì? | `results/tuning/<branch>/tuning_report.html` (offline) + `trials.csv` + 7 PNG |
| 8 | Notebook tách hay gộp? | **2 notebook tách biệt**: `tune_face_colab.ipynb` + `tune_audio_colab.ipynb` |

## 11. Trạng thái triển khai (2026-12-02)

| Hạng mục | File | Trạng thái |
|---|---|---|
| Siêu tham số mới trong Trainer | `src/training/trainer.py` | ✅ `label_smoothing`, `class_weight_power` |
| Random search | `src/training/tuner.py` | ✅ `trials.csv`, `--resume-trials`, `best_config.json` |
| Baseline + final train | `src/training/baseline.py` | ✅ `--mode baseline` / `--mode final` |
| So sánh variant | `src/training/variant_search.py` | ✅ `best_variant.json` |
| Báo cáo tuning | `src/evaluation/tuning_report.py` | ✅ 7 biểu đồ + `tuning_report.html` offline |
| Không gian tìm kiếm | `configs/tuning_space.yaml` | ✅ **4 HP × 4 giá trị** (256 tổ hợp), grid search, 15 epoch/trial, patience 10 |
| Notebook Colab | `notebooks/tune_{face,audio}_colab.ipynb` | ✅ 31 cell, tải `data.7z` bằng `gdown` |
| Sinh notebook | `scripts/build_tuning_notebooks.py` | ✅ |
| Test E2E pipeline | `scripts/check_tuning_e2e.py` | ✅ PASS cả 2 nhánh |
| Test thực thi notebook | `scripts/check_tuning_notebooks_exec.py` | ✅ mock Colab, chạy tuần tự từng ô |
| Test syntax notebook | `scripts/check_notebooks.py` | ✅ 4 notebook parse OK |
| Unit test | `tests/unit` | ✅ 25/25 |

### Lệnh chạy tương đương (ngoài Colab)

```bash
# 1. Baseline
python -m src.training.baseline --branch face --mode baseline \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 40 --patience 10

# 2. Tuning
python -m src.training.tuner --branch face --trials 30 \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 20 --patience 10

# 3. So sánh variant
python -m src.training.variant_search --branch face \
  --best-config results/tuning/face/best_config.json \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 5

# 4. Train final
python -m src.training.baseline --branch face --mode final \
  --best-config results/tuning/face/best_config.json \
  --variant <variant thắng> \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 40 --patience 10

# 5. Báo cáo
python -m src.evaluation.tuning_report --branch face \
  --trials-csv results/tuning/face/trials.csv \
  --baseline-dir results/runs/baseline_face \
  --final-dir results/runs/final_face
```
