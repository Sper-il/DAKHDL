# Training — Quy trình huấn luyện Emotion Fusion

> Tài liệu vận hành train 2 nhánh. Đồng bộ với `configs/train_config.yaml` và `src/training/`.

## 1. Nguyên tắc
- Train riêng từng nhánh (face, audio), không train chung để tránh lệch tốc độ học.
- Mỗi lần train sinh một folder `results/runs/<ts>_<branch>/` mới, không ghi đè.
- Best checkpoint chọn theo `val_f1_macro`, không theo loss train.
- Mọi lần train đều lưu `config.yaml` để reproduce từ seed + config.

## 2. Config huấn luyện
File `configs/train_config.yaml`:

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

## 3. Trainer
Mã nguồn `src/training/trainer.py::Trainer`:

- `train_one_epoch(epoch)`: forward, `CrossEntropyLoss`, AMP khi có CUDA, clip grad `max_norm=1.0`, step scheduler `CosineAnnealingLR`.
- `validate()`: `model.eval()` + `torch.no_grad()`, trả về `{loss, acc, f1_macro}`.
- `save_checkpoint(epoch, name)`: lưu `{epoch, model, opt, sched, best_f1, seed}` vào `models/checkpoints/<branch>/`. Ghi **atomic** (`.tmp` → `replace`) để không hỏng checkpoint khi bị kill giữa chừng.
- `resume_from(path)`: load lại model + optimizer + scheduler + epoch, tiếp tục từ `epoch+1`.
- `fit()`: lặp epoch, lưu `last.pt` mỗi epoch, lưu `best.pt` + `best.state.pt` khi `f1_macro` cải thiện, early stopping sau `patience=7` epoch không cải thiện, log TensorBoard vào `run_dir/tb/`.

### 3.1 Mixed precision (AMP) — tương thích PyTorch mới

```python
# PyTorch >= 2.4: dùng API mới torch.amp.* (torch.cuda.amp.* đã deprecated)
self.use_amp = mixed_precision and self.device == "cuda"
self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
```

- Trên CPU (không CUDA): `GradScaler` **không** được tạo → tránh lỗi `unscale_` / `scaler.step`.
- Trên GPU không hỗ trợ fp16: có thể tắt bằng `mixed_precision: false` trong `configs/train_config.yaml`.
- Dùng `torch.amp.autocast("cuda", dtype=torch.float16)`.

### 3.2 Seed
`set_seed(seed)` cố định Python, NumPy, Torch (`manual_seed`, `cuda.manual_seed_all`), bật `cudnn.deterministic=True` và `cudnn.benchmark=False` để run reproducible. Giá trị seed ghi vào `config.yaml` và `metrics.json`.

### 3.3 Artifact sinh ra mỗi run

```
results/runs/<ts>_<branch>/
├── config.yaml           # branch + variant + seed + train/data/model config
├── logs.txt              # log dạng text (FileHandler)
├── metrics.json          # history + best + device + số tham số
├── plots/loss_curve.png  # loss train/val + F1/acc val
└── tb/                   # log TensorBoard
```

`metrics.json` được ghi lại **sau mỗi epoch** → nếu Colab bị kill giữa chừng vẫn còn kết quả.

## 4. Lệnh chạy
```bash
# Sanity check 2 epoch, overfit 1 batch nhỏ
python -m src.training --branch face \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --sanity

python -m src.training --branch audio \
  --train-csv data/splits/audio_wav_hq_train.csv \
  --val-csv data/splits/audio_wav_hq_val.csv --sanity

# Train full
python -m src.training --branch face \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 30

python -m src.training --branch audio \
  --train-csv data/splits/audio_wav_hq_train.csv \
  --val-csv data/splits/audio_wav_hq_val.csv --epochs 30

# Resume (Colab bị ngắt giữa chừng)
python -m src.training --branch face \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv \
  --resume models/checkpoints/face/last.pt
```

| Flag | Tác dụng |
|---|---|
| `--epochs N` | Ghi đè số epoch trong config |
| `--variant NAME` | Ghi đè variant trong `model_config.yaml` |
| `--seed N` | Ghi đè seed trong config |
| `--resume PATH` | Resume từ checkpoint (load model + opt + sched + epoch) |
| `--run-dir PATH` | Chỉ định thư mục run (mặc định `results/runs/<ts>_<branch>`) |
| `--sanity` | Chỉ 32 mẫu train + 16 mẫu val, 2 epoch |
| `--config/--data-config/--model-config` | Ghi đè đường dẫn yaml |

## 5. Baseline → Tuning siêu tham số → Train final (yêu cầu đề tài)

Quy trình đầy đủ: **baseline** (cấu hình mặc định) → **tìm siêu tham số**
(5 siêu tham số × 5 giá trị, 20 epoch/trial) → **chọn model tốt nhất** →
**train final** (40 epoch, dừng nếu 10 epoch không cải thiện).

| Bước | Lệnh | Kết quả |
|---|---|---|
| 1 | `python -m src.training.baseline --mode baseline` | `results/runs/baseline_<branch>/` |
| 2 | `python -m src.training.tuner --trials N` | `results/tuning/<branch>/trials.csv` |
| 3 | `python -m src.training.variant_search` | `.../variants/best_variant.json` |
| 4 | `python -m src.training.baseline --mode final` | `results/runs/final_<branch>/` |
| 5 | `python -m src.evaluation.tuning_report` | `tuning_report.html` + biểu đồ |

> Chi tiết từng bước, lệnh chạy, output, DoD: **`docs/spec_tuning.md`**.

### 5.1. Không gian tìm kiếm — 5 siêu tham số × 5 giá trị

`configs/tuning_space.yaml`:

```yaml
face:
  model_variants:
    - {name: resnet50_gray, backbone: resnet50, pretrained: true}
    - {name: resnet50_gray_nopretrain, backbone: resnet50, pretrained: false}
    - {name: efficientnet_b0_gray, backbone: efficientnet_b0, pretrained: true}
    - {name: efficientnet_b2_gray, backbone: efficientnet_b2, pretrained: true}
    - {name: vit_small_gray, backbone: vit_small, pretrained: true}
  hyperparameters:
    learning_rate: [0.0001, 0.0003, 0.001, 0.003, 0.01]
    weight_decay: [0.00001, 0.0001, 0.001, 0.01, 0.0005]
    dropout: [0.0, 0.1, 0.2, 0.3, 0.5]
    label_smoothing: [0.0, 0.05, 0.1, 0.15, 0.3]
    class_weight_power: [0.0, 0.25, 0.5, 0.75, 1.5]
audio:
  model_variants:
    - {name: cnn_mel_4blocks, input: mel}
    - {name: bilstm_mel, input: mel}
    - {name: wav2vec2_base, input: waveform}
    - {name: wav2vec2_base_finetune, input: waveform}
  hyperparameters:
    learning_rate: [0.0001, 0.0003, 0.001, 0.003, 0.01]
    weight_decay: [0.00001, 0.0001, 0.001, 0.01, 0.0005]
    dropout: [0.0, 0.1, 0.2, 0.3, 0.5]
    label_smoothing: [0.0, 0.05, 0.1, 0.15, 0.3]
    spec_augment_prob: [0.0, 0.1, 0.3, 0.5, 0.7]

epochs: 20          # epoch cho moi trial
patience: 10
objective: val_f1_macro
```

> 5⁵ = 3.125 tổ hợp → **random search** (grid search đầy đủ không khả thi).
> `batch_size` **không** nằm trong tuning space (ảnh hưởng tốc độ nhiều hơn chất lượng).

### 5.2. Siêu tham số mới trong Trainer

`src/training/trainer.py` hỗ trợ thêm 2 tham số (cũ chưa có):

```python
# label_smoothing -> CrossEntropyLoss(label_smoothing=X)
# class_weight_power -> weight = (1/count) ** power, chuẩn hóa mean = 1
# power = 0 -> None (không dùng trọng số)
```

`spec_augment_prob` truyền vào `SpecAugment(p=...)` của `src/data/audio_transforms.py`.

### 5.3. Chạy tuning

```bash
python -m src.training.tuner --branch face \
  --space configs/tuning_space.yaml --trials 30 \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv \
  --epochs 20 --patience 10 --variant resnet50_gray

python -m src.training.tuner --branch audio \
  --space configs/tuning_space.yaml --trials 20 \
  --train-csv data/splits/audio_wav_hq_train.csv \
  --val-csv data/splits/audio_wav_hq_val.csv \
  --epochs 20 --patience 10 --variant cnn_mel_4blocks
```

Kết quả `results/tuning/<branch>/`:

```
trials.csv              # ghi ngay sau moi trial -> an toan khi Colab bi kill
best_config.json        # trial thang + 5 sieu tham so cua no
tuning_space_used.yaml  # ke hoach trial da sinh (deterministic)
trial_001/ ... trial_N/ # checkpoint + metrics.json tung trial
```

| Flag | Tác dụng |
|---|---|
| `--trials N` | Số trial random search |
| `--epochs N` | Epoch mỗi trial (mặc định 20) |
| `--patience N` | Early stopping trong trial |
| `--variant NAME` | Variant dùng cho tuning |
| `--resume-trials` | Bỏ qua trial đã hoàn thành (đọc `trials.csv`) |

### 5.4. So sánh model variant → chọn model tốt nhất

```bash
python -m src.training.variant_search --branch face \
  --best-config results/tuning/face/best_config.json \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv --epochs 5
```

Chạy **mỗi variant 5 epoch** với cấu hình thắng → so sánh `val_f1_macro` →
`best_variant.json` chứa model tốt nhất.

### 5.5. Train final (40 epoch, patience 10)

```bash
python -m src.training.baseline --branch face --mode final \
  --best-config results/tuning/face/best_config.json \
  --variant resnet50_gray \
  --train-csv data/splits/face_hq_train.csv \
  --val-csv data/splits/face_hq_val.csv \
  --epochs 40 --patience 10
```

### 5.6. Báo cáo tuning (biểu đồ)

```bash
python -m src.evaluation.tuning_report --branch face \
  --trials-csv results/tuning/face/trials.csv \
  --baseline-dir results/runs/baseline_face \
  --final-dir results/runs/final_face
```

Sinh 7 biểu đồ trong `results/tuning/<branch>/plots/`:

| Biểu đồ | Ý nghĩa |
|---|---|
| `plot_trial_scatter.png` | F1 từng trial, điểm thắng tô đậm đỏ |
| `plot_trial_histogram.png` | Phân bố F1 giữa các trial |
| `plot_hp_importance.png` | \|tương quan\| từng siêu tham số với F1 |
| `plot_hp_effect.png` | Boxplot F1 theo từng giá trị của mỗi siêu tham số |
| `baseline_dir.png` / `final_dir.png` | Loss + F1 + cấu hình theo epoch |
| `comparison_bar.png` | Baseline vs Final (F1 + accuracy) |

Kèm `tuning_report.html` — offline 100%, ảnh nhúng base64.

### 5.7. Quy tắc chọn model

- Chọn theo **`val_f1_macro` cao nhất** trên tập val.
- **Không** dùng test set để chọn — chỉ chạy test 1 lần sau khi đã chốt model.
- Train final 40 epoch với cấu hình thắng + variant thắng.
- Ghi bảng so sánh baseline vs tuned vs final vào `docs/progress_status.md`.

### 5.8. Notebook Colab

`notebooks/tune_face_colab.ipynb` và `notebooks/tune_audio_colab.ipynb` chạy
toàn bộ quy trình trên T4: tải `data.7z` từ Google Drive (gdown) → giải nén →
baseline → tuning → báo cáo → so sánh variant → train final → eval → biểu đồ →
lưu Drive. Sinh lại bằng `python scripts/build_tuning_notebooks.py`.

## 6. Output mỗi lần train
```
results/runs/<ts>_<branch>/
├── config.yaml   # branch + train + data + model đã dùng
├── tb/           # log TensorBoard (loss/train, loss/val, f1/val)
models/checkpoints/<branch>/
├── best.pt       # full checkpoint tốt nhất
├── best.state.pt # chỉ state_dict model tốt nhất
└── last.pt       # checkpoint epoch cuối
```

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
