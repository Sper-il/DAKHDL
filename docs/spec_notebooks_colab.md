# Đặc tả: 2 notebook Colab train (mặt + tiếng)

> Bản nháp để bạn duyệt trước khi viết file `.ipynb`. Sửa trực tiếp file này nếu cần đổi.

## 1. Mục đích

2 notebook `.ipynb` để bạn upload lên Google Colab và train 2 nhánh độc lập:

| File | Nhánh | Nội dung |
|---|---|---|
| `notebooks/train_face_colab.ipynb` | Mặt | Chuẩn bị dữ liệu ảnh → train ResNet-50 → đánh giá val/test → tải checkpoint |
| `notebooks/train_audio_colab.ipynb` | Tiếng | Chuẩn bị dữ liệu WAV → train CNN+Mel / BiLSTM / Wav2Vec2 → đánh giá val/test → tải checkpoint |

## 2. Vấn đề cần giải quyết trước

### 2.1 Dữ liệu chưa có trên Colab

Repo có code build đầy đủ nhưng **dữ liệu gốc phải tải lại** (~27 GB). Có 2 lựa chọn:

| | A. Tải lại từ nguồn | B. Đóng gói sẵn |
|---|---|---|
| Cách | Chạy script `download_*` trong notebook | Bạn zip `data/processed/` + `data/splits/` rồi upload Drive |
| Ưu | Không tốn Drive, tự động | Nhanh, không phụ thuộc Kaggle API key |
| Nhược | Cần Kaggle key, tốn ~40–60 phút tải | Tốn ~27 GB Drive, bạn phải tự zip |

→ **Đề xuất: hỗ trợ cả 2.** Notebook có 1 cell `MODE = "auto"`:
- `"auto"`: thử tải lại; nếu không đủ dữ liệu thì báo cáo hướng dẫn dùng Drive
- `"drive"`: đọc từ Google Drive (bạn mount + copy vào `/content/DAKHDL`)
- `"kaggle"`: ép tải lại từ đầu

### 2.2 Cần Kaggle API key

`download_fer.py` và `download_cremad.py` dùng `kagglehub` → cần `kaggle.json`. Notebook sẽ có cell dán key thủ công (an toàn hơn `!kaggle` secret trong Colab).

### 2.3 Colab bị giới hạn thời gian

- Colab free: ~12 giờ/phiên, GPU T4 (đủ cho 30 epoch ResNet-50 với 70k ảnh 48×48)
- Nếu session bị ngắt → dùng Google Drive checkpoint mỗi epoch để resume

## 3. Quy trình chung của mỗi notebook

```
Cell 0: Cài đặt thư viện + kiểm tra GPU
Cell 1: Cấu hình (MODE, VARIANT, EPOCHS, BATCH_SIZE, SEED...)
Cell 2: Clone repo / mount Drive / copy dữ liệu
Cell 3: Chuẩn bị dữ liệu (tải hoặc dùng Drive) → verify số lượng
Cell 4: Kiểm tra split (số mẫu/lớp, leakage speaker)
Cell 5: Train (30 epoch, early stopping, checkpoint mỗi epoch → Drive)
Cell 6: Đánh giá val/test (accuracy, F1-macro, F1 theo lớp, confusion matrix)
Cell 7: Vẽ biểu đồ (loss curve, confusion matrix) + in bảng per-class
Cell 8: Tải checkpoint + metrics.json về máy
Cell 9: (tùy chọn) Test inference 1 file thật
```

## 4. Chi tiết từng cell

### Cell 0 — Môi trường

```python
!pip install -q torch torchvision torchaudio transformers albumentations \
    opencv-python librosa soundfile scikit-learn matplotlib pandas pyyaml \
    tensorboard kagglehub huggingface_hub datasets
```
- In `torch.cuda.is_available()`, tên GPU
- Cảnh báo nếu không có GPU (sẽ chậm ~50×)

### Cell 1 — Cấu hình

Biến quan trọng (bạn có thể sửa):

| Biến | Mặt | Tiếng | Ý nghĩa |
|---|---|---|---|
| `MODE` | `"auto"` | `"auto"` | `auto` / `drive` / `kaggle` |
| `VARIANT` | `"resnet50_gray"` | `"cnn_mel_4blocks"` | Model dùng (xem bảng dưới) |
| `EPOCHS` | `30` | `30` | Số epoch |
| `BATCH_SIZE` | `64` | `32` | Batch size |
| `LR` | `3e-4` | `3e-4` | Learning rate (ViT khuyến nghị `1e-4`) |
| `SEED` | `42` | `42` | Random seed |
| `SAVE_TO_DRIVE` | `True` | `True` | Lưu checkpoint mỗi epoch lên Drive |

**Biến thể có sẵn:**
- Mặt: `resnet50_gray`, `resnet50_gray_nopretrain`, `efficientnet_b0_gray`, `efficientnet_b2_gray`, `vit_small_gray`
- Tiếng: `cnn_mel_4blocks`, `bilstm_mel`, `wav2vec2_base`, `wav2vec2_base_finetune`

### Cell 2 — Repo + Drive

```python
!git clone https://github.com/Sper-il/DAKHDL.git
```
- Mount Drive: `from google.colab import drive; drive.mount('/content/drive')`
- Copy `DAKHDL` từ Drive vào `/content/DAKHDL` nếu `MODE="drive"`

### Cell 3 — Chuẩn bị dữ liệu

**Nhánh mặt** (`MODE="kaggle"`):
1. `python -m src.data.download_fer` → `data/raw/fer2013.csv`
2. `python -m src.data.download_face_extra` → ảnh contempt/boredom/excited
3. `python -m src.data.build_face_10k` → `data/processed/face_10k/` + `data/splits/face_10k_*.csv`
4. `python -m src.data.make_hq_splits` → `data/splits/face_hq_*.csv` (val/test real-only)

**Nhánh tiếng** (`MODE="kaggle"`):
1. `python -m src.data.download_asvp` → `data/raw/asvp/`
2. `python -m src.data.download_cremad` → `data/raw/crema/`
3. `python -m src.data.make_splits` → `data/splits/audio_*.csv` (RAVDESS + CREMA-D + ASVP, split theo speaker)
4. `python -m src.data.build_audio_wav_10k` → `data/processed/audio_wav_10k/` + `audio_wav_hq_*.csv`

> ⚠️ **Cảnh báo:** pipeline audio đầy đủ cần RAVDESS (chưa có script download trong repo, phải tải thủ công từ Zenodo) + CREMA-D + ASVP-ESD + MEAD. Trên Colab, tôi đề xuất **dùng `MODE="drive"`** với bộ WAV đã build sẵn — nhanh và chắc chắn hơn.

**Verify:** in ra số mẫu từng lớp trong train/val/test, khẳng định file tồn tại.

### Cell 4 — Kiểm tra split

- Bảng số mẫu/lớp (train = 7.000/lớp, val/test lệch nhưng cân bằng với nhau)
- Check leakage speaker cho audio: `train∩val`, `train∩test`, `val∩test` phải = 0

### Cell 5 — Train

Dùng lại đúng trainer của repo (`src/training/trainer.py`) để kết quả khớp local:
- AdamW, CosineAnnealingLR, early stopping `patience=7` theo `val_f1_macro`
- Gradient clipping 1.0, mixed precision (tự bật khi có CUDA)
- Checkpoint `best.pt` + `last.pt` sau mỗi epoch → copy sang Drive

### Cell 6 — Đánh giá

Dùng `src/evaluation/metrics.py`:
- accuracy, F1-macro, F1-weighted
- F1/precision/recall **theo từng lớp** (quan trọng vì val/test lệch mạnh)
- confusion matrix 10×10

### Cell 7 — Biểu đồ

- Loss curve (train/val)
- Confusion matrix (matplotlib, không cần seaborn)
- Bar chart F1 theo lớp

### Cell 8 — Xuất kết quả

- `metrics.json` (val + test + per-class)
- `confusion_matrix.png`, `loss_curve.png`
- `best.pt` → tải về máy qua `files.download()`

### Cell 9 — Test inference

Upload 1 ảnh / 1 file WAV → dựng cảm xúc + confidence.

## 5. Quyết định cần bạn xác nhận

| # | Câu hỏi | Đề xuất của tôi |
|---|---|---|
| 1 | Nguồn dữ liệu trên Colab: tải lại hay dùng Drive? | **Hỗ trợ cả 2**, mặc định `auto` (thử Drive trước vì nhanh) |
| 2 | Có cần ô tích hợp luôn phần **fusion** trong 1 notebook không? | **Không** — tách 2 notebook như yêu cầu; fusion làm ở notebook thứ 3 sau |
| 3 | Có cần chạy **nhiều variant** trong 1 lần upload không? | **Không** — mỗi notebook 1 variant, đổi qua biến `VARIANT`. Dễ so sánh hơn |
| 4 | Train bao nhiêu epoch? | **30** (đúng config repo), có thể giảm còn 10 để test nhanh |
| 5 | Lưu checkpoint lên Drive mỗi epoch? | **Có** — tránh mất khi Colab ngắt session |
| 6 | Có cần notebook tải sẵn trọng số pretrained không? | **Không** — torchvision/HF tự tải, nhưng cell sẽ báo thời gian chờ |

## 6. Thứ tự bạn dùng

```
1. Bạn: zip data/processed/ + data/splits/ → upload lên Drive
2. Mở train_face_colab.ipynb trên Colab
3. Cell 1: MODE="drive", VARIANT="resnet50_gray"
4. Runtime > Run all (~1–2 giờ với T4)
5. Cell 8: tải best.pt + metrics.json về máy
6. Lặp lại với train_audio_colab.ipynb
7. (Sau) Notebook fusion: load 2 checkpoint, tune w_face trên val, eval test
```

## 7. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Colab ngắt session giữa chừng | Checkpoint mỗi epoch → Drive; có cell resume |
| Kaggle API key hết hạn | Fallback: dùng `MODE="drive"` hoặc tải thủ công |
| Colab free giới hạn GPU | Dùng T4; nếu hết quota thì chạy local CPU (chậm hơn nhiều) |
| `git clone` không có dataset | Cần `MODE="drive"` hoặc chạy script tải ở Cell 3 |
| Wav2Vec2 quá nặng cho Colab free | T4 16GB vẫn đủ với batch 8–16 + fp16 |

## 8. File sẽ tạo

```
notebooks/train_face_colab.ipynb     # notebook mặt
notebooks/train_audio_colab.ipynb    # notebook tiếng
```

Không đụng vào code repo hiện có (trừ khi cần thêm helper nhỏ).
