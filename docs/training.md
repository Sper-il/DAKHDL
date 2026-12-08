# Training — Quy trình huấn luyện Emotion Fusion

> Tài liệu vận hành train 2 nhánh. Đồng bộ với `configs/train_config.yaml` và `src/training/`.

## 1. Nguyên tắc
- Train riêng từng nhánh (face, audio), không train chung để tránh lệch tốc độ học.
- Mỗi lần train sinh một folder `results/runs/<ts>/` mới, không ghi đè.
- Best checkpoint chọn theo `val_f1_macro`, không theo loss train.
- Mọi lần train đều lưu `config.yaml` để reproduce từ seed + config.

## 2. Config huấn luyện

> ⚠️ **Có 2 CLI train, dùng 2 bộ config khác nhau.** Đừng nhầm.

| CLI | Bộ config đọc | Dùng khi |
|---|---|---|
| `python -m src.training --branch <face\|audio>` | `configs/train_config.yaml` + `configs/data_config.yaml` + `configs/model_config.yaml` | Trainer chuẩn skill (`src/training/trainer.py`), theo dõi TensorBoard đơn giản |
| `python -m src.training.train_cli --config configs/<face\|audio>.yaml` | `configs/face.yaml` / `configs/audio.yaml` (+ mặc định trong `src/config_runtime.py`) | Trainer giàu log (`src/training/trainer_legacy.py`) — **bộ đã tạo ra checkpoint thực tế** trong `results/runs/` |

### 2a. `configs/train_config.yaml` (CLI `python -m src.training`)

```yaml
seed: 42
optimizer: AdamW
learning_rate: 0.0003
weight_decay: 0.0001
epochs: 30
scheduler: CosineAnnealingLR
early_stopping:
  patience: 7
  monitor: val_f1_macro
gradient_clipping: 1.0
mixed_precision: true
checkpoint_dir: models/checkpoints
```

Batch size nằm trong `configs/data_config.yaml`: mặt 64, tiếng 32. Sanity check dùng batch 8.

### 2b. `configs/face.yaml` / `configs/audio.yaml` (CLI `train_cli`)

```yaml
# configs/face.yaml
name: face_resnet18
branch: face
num_classes: 7
model: {pretrained: true, remove_maxpool: false, input_size: 96, dropout: 0.35}
train: {epochs: 20, batch_size: 128, lr: 0.0001, weight_decay: 0.0005, class_weight: none}

# configs/audio.yaml
name: audio_cnn
branch: audio
num_classes: 7
model: {dropout: 0.45}
train: {epochs: 60, batch_size: 64, lr: 0.001, weight_decay: 0.001, class_weight: inv_sqrt}
augment: {freq_mask: 24, time_mask: 32, n_masks: 2}
```

Các key còn lại (`warmup_epochs`, `min_lr_ratio`, `grad_clip`, `amp`, `num_workers`, `early_stop_patience`, `early_stop_metric`, `device`, `logging.*`) lấy từ mặc định trong `src/config_runtime.py::CAU_HINH_MAC_DINH` — ghi đè được bằng `--set`.

> ✅ **Giá trị trong config ĐÃ khớp checkpoint đã train** (sửa 2026-12-04, xem D-17):
> - Mặt (`20261202-055803`): `input_size=96`, `dropout=0.35`, `lr=0.0001`, `weight_decay=0.0005`, `class_weight=none`, `epochs=20`.
> - Tiếng (`20261117-063812`): `dropout=0.45`, `lr=0.001`, `weight_decay=0.001`, `class_weight=inv_sqrt`, `freq_mask=24`, `time_mask=32`, `epochs=60`.
>
> Verify: `load_state_dict(ckpt["model"], strict=False)` → **missing=0, unexpected=0** cho cả 2 nhánh. Train lại từ config này sẽ ra đúng kiến trúc của checkpoint gốc.
>
> `configs/model_config.yaml` (dùng bởi CLI `python -m src.training`) cũng đã đồng bộ: `face.input_size=96`, `face.dropout=0.35`, `audio.dropout=0.45`.

## 3. Trainer
Mã nguồn `src/training/trainer.py::Trainer`:

- `train_one_epoch(epoch)`: forward, `CrossEntropyLoss`, AMP khi có CUDA, clip grad `max_norm=1.0`, step scheduler `CosineAnnealingLR`.
- `validate()`: `model.eval()` + `torch.no_grad()`, trả về `{loss, acc, f1_macro}`.
- `save_checkpoint(epoch, name)`: lưu `{epoch, model, opt, sched, best_f1}` vào `models/checkpoints/<branch>/`.
- `fit()`: lặp epoch, lưu `last.pt` mỗi epoch, lưu `best.pt` + `best.state.pt` khi `f1_macro` cải thiện, early stopping sau `patience=7` epoch không cải thiện, log TensorBoard vào `run_dir/tb/`.

## 4. Lệnh chạy

### 4a. CLI chuẩn skill — `python -m src.training`
```bash
# Sanity check 2 epoch, overfit 1 batch nhỏ
python -m src.training --branch face \
  --train-csv data/splits/face_train.csv \
  --val-csv data/splits/face_val.csv --sanity

python -m src.training --branch audio \
  --train-csv data/splits/audio_train.csv \
  --val-csv data/splits/audio_val.csv --sanity

# Train full
python -m src.training --branch face \
  --train-csv data/splits/face_train.csv \
  --val-csv data/splits/face_val.csv

python -m src.training --branch audio \
  --train-csv data/splits/audio_train.csv \
  --val-csv data/splits/audio_val.csv
```

Flag `--epochs N` ghi đè số epoch, `--config/--data-config/--model-config` ghi đè đường dẫn yaml.

### 4b. CLI giàu log — `python -m src.training.train_cli` (đã dùng để train checkpoint thực tế)
```bash
python -m src.training.train_cli --config configs/face.yaml  --set data_root=<data_root>
python -m src.training.train_cli --config configs/audio.yaml --set data_root=<data_root>

# Tiếp tục run bị ngắt
python -m src.training.train_cli --config configs/face.yaml --run-dir results/runs/<tên> --resume

# Fine-tune từ checkpoint có sẵn
python -m src.training.train_cli --config configs/face.yaml --init-ckpt <best.pt> --set train.lr=0.0005
```

## 5. Tìm kiếm siêu tham số (5 tham số × 5 giá trị) — CODE ĐÃ CÓ, CHƯA CHẠY TRAIN THẬT

> **Cập nhật 2026-12-07:** đã **xoá 5 file model phụ** → không gian tìm kiếm chỉ còn **1 model variant mỗi nhánh** (`resnet18_gray` mặt, `cnn_mel_4blocks` tiếng) — đúng 2 model của thiết kế cuối cùng. Tuning siêu tham số **không** đổi kiến trúc, chỉ tối ưu siêu tham số.
>
> **Cập nhật 2026-12-04 (sau khi gộp `origin/main` — `docs/decisions.md` D-21):** **code khối T đã có trong repo**:
> - `configs/tuning_space.yaml` — không gian tìm kiếm: 1 variant mỗi nhánh × **4 siêu tham số × 4 giá trị** (4⁴ = **256 tổ hợp**), chọn theo `val_f1_macro`.
> - `src/training/tuner.py` — **grid search** thử hết 256 tổ hợp (không random, deterministic), 15 epoch/trial, hỗ trợ `--resume-trials`.
> - `src/training/variant_search.py` — so sánh các biến thể model.
> - `src/training/baseline.py` — chế độ `baseline` / `final` (đọc `best_config.json`).
> - `src/training/colab_perf.py` — tối ưu Colab T4 (`torch.compile`, AMP, tự chọn batch size / num_workers).
> - `src/models/architecture.py` — tham số `variant` + `FACE_VARIANTS` / `AUDIO_VARIANTS`.
>
> ⚠️ **Còn lại:** (1) `src/training/__main__.py` **chưa có** subcommand `tune` → dùng `python -m src.training.tuner`; (2) **chưa chạy train thật** — cần máy có GPU + dữ liệu đầy đủ (`data/` bị `.gitignore`, đang nằm ở máy khác).

Kế hoạch: mỗi nhánh thử **1 model variant** × **4 siêu tham số** (mỗi tham số 4 giá trị) = **grid search 256 tổ hợp**, so sánh theo `val_f1_macro`, chọn cấu hình tốt nhất.

> Chi tiết đầy đủ (từng bước, lệnh chạy, output, DoD): **`docs/plan_remaining.md` — Bước 1.3 → 1.6**.

**Khai báo không gian tìm kiếm** — `configs/tuning_space.yaml` (đã có trong repo):
```yaml
face:
  model_variants:
    - {name: resnet18_gray, backbone: resnet18, pretrained: true}
  hyperparameters:
    learning_rate: [0.0001, 0.0003, 0.001, 0.003, 0.01]
    weight_decay: [0.00001, 0.0001, 0.001, 0.00005, 0.0005]
    batch_size: [32, 64, 128, 16, 256]
    dropout: [0.0, 0.1, 0.3, 0.4, 0.5]
    label_smoothing: [0.0, 0.05, 0.1, 0.2, 0.3]
  epochs: 20
  patience: 10
  objective: val_f1_macro
```

**Chạy** — `src/training/tuner.py` (đã có trong repo):
```bash
# ⚠️ CLI `python -m src.training tune` CHƯA được cài đặt — `src/training/__main__.py`
# hiện chỉ có `--branch/--config/--data-config/--model-config/--train-csv/--val-csv/--epochs/--sanity`.
# Dùng module riêng: `python -m src.training.tuner`.
python -m src.training.tuner --branch face \
  --space configs/tuning_space.yaml --trials 40 \
  --train-csv data/splits/face_hq_train.csv --val-csv data/splits/face_hq_val.csv

python -m src.training.tuner --branch audio \
  --space configs/tuning_space.yaml --trials 40 \
  --train-csv data/splits/audio_hq_train.csv --val-csv data/splits/audio_hq_val.csv
```

**4 siêu tham số được chỉnh** (mỗi tham số 4 giá trị — xem `configs/tuning_space.yaml`):

| # | Tham số | Mặt — giá trị thử | Tiếng — giá trị thử |
|---|---------|-------------------|--------------------|
| 1 | `learning_rate` | 1e-4 / 3e-4 / 1e-3 / 3e-3 | (giống mặt) |
| 2 | `weight_decay` | 1e-5 / 1e-4 / 5e-4 / 1e-3 | (giống mặt) |
| 3 | `dropout` | 0,0 / 0,1 / 0,2 / 0,35 | 0,0 / 0,1 / 0,2 / 0,45 |
| 4 | `label_smoothing` | 0,0 / 0,05 / 0,1 / 0,2 | `spec_augment_prob`: 0,0 / 0,1 / 0,3 / 0,5 |

> `batch_size` **không** tune (ảnh hưởng tốc độ nhiều hơn chất lượng; cố định theo VRAM T4): 64 (mặt) / 32 (tiếng).

**Output:**
```
results/tuning/<branch>/
├── trials.csv   # trial_id, variant, learning_rate, weight_decay, dropout,
│                # label_smoothing / spec_augment_prob, val_f1_macro, val_acc,
│                # val_loss, train_time_s, best_epoch, status
├── best_config.json     # cấu hình thắng + top-5
└── tuning_space_used.yaml   # space + kế hoạch 256 trial đã dùng
models/checkpoints/<branch>/
├── tuning_best.pt           # checkpoint của trial thắng
└── tuning_best_config.yaml  # cấu hình thắng, dùng để train full lại
```

**Quy tắc chọn model:**
- Chọn theo **`val_f1_macro` cao nhất** trên tập val.
- **Không** dùng test set để chọn — chỉ chạy test 1 lần sau khi đã chốt model.
- Sau khi chốt, train full **60 epoch** (patience 15) với config thắng để ra checkpoint chính thức.
- Ghi bảng so sánh baseline vs tuned vào `docs/progress_status.md` và `docs/decisions.md`.
- Nâng lên **Optuna** nếu có thời gian — grid search 256 tổ hợp đã hợp lý với ngân sách GPU; Optuna hữu ích khi mở rộng không gian (>10 HP hoặc >1000 tổ hợp).

## 6. Output mỗi lần train
```
results/runs/<ts>/
├── config.yaml     # branch + train + data + model đã dùng (để reproduce)
├── train.log       # nhật ký văn bản có dấu thời gian
├── results.json    # kết quả cuối (best_epoch, best_val, splits.{val,test})
├── data_summary.json # số lượng mẫu mỗi lớp + mean/std đã dùng
├── model.txt       # cấu trúc model + tổng số tham số
├── epochs.csv      # mỗi epoch: train/val loss, acc, macro_f1, lr, grad_norm
├── per_class.csv   # mỗi epoch, mỗi lớp: precision/recall/F1/support
├── params.csv      # mỗi epoch, mỗi tensor tham số: w_norm, delta_norm, update_ratio, grad_norm
├── steps.csv       # mỗi N bước: loss, batch_acc, lr, grad_norm
├── plots/          # đồ thị train/val + heatmap tham số
└── tb/             # log TensorBoard (loss/train, loss/val, f1/val, histogram)
```

Checkpoint được lưu vào `results/runs/<ts>/` (`best.pt`, `best.state.pt`, `last.pt`) — **không** phải `models/checkpoints/`. Thư mục `models/checkpoints/` chỉ do CLI `python -m src.training` (trainer chuẩn skill) dùng.

> Bộ log chi tiết (`train.log`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`) do `src/training/trainer_legacy.py` sinh ra — đây là bộ code đã tạo ra checkpoint trong `results/runs/`.

## 7. Tiền kiểm bắt buộc
- Overfit 1 batch nhỏ (`--sanity`) phải giảm loss về gần 0 trước khi train full.
- Chạy thử 1 epoch trên subset để ước lượng thời gian và VRAM.
- Seed cố định 42 cho Python, NumPy, PyTorch, ghi trong config.
- Val luôn dùng transform không augment, `model.eval()` + `torch.no_grad()`.
- **⚠️ `--sanity` ghi đè `best.pt`** của nhánh đó. Sau khi chạy sanity phải train thật lại, nếu không checkpoint sẽ là của lần sanity và không dùng được để eval.

## 8. Xử lý sự cố
| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|------------|------------------------|------------|
| Loss NaN | LR quá cao, thiếu clipping, AMP overflow | Giảm LR, giữ `gradient_clipping=1.0`, tắt AMP thử |
| Train/val gap lớn | Overfit, mất cân bằng lớp | Tăng augment, weight decay, dropout, dùng class weight |
| Không cải thiện F1 val | LR sai, scheduler sai, data leakage | Kiểm tra split theo speaker, xem confusion matrix |
| Hết VRAM | Batch quá lớn khi train 2 nhánh | Train riêng từng nhánh, giảm batch 64→32 (mặt), 32→16 (tiếng) |
