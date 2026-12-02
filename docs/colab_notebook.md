# Notebook Colab — Hướng dẫn train 2 nhánh trên Google Colab

> 2 notebook `.ipynb` để train nhánh mặt và nhánh tiếng trên Colab T4.
> Chi tiết thiết kế: `docs/spec_notebooks_colab.md`.

| File | Nhánh | Variant mặc định |
|---|---|---|
| `notebooks/train_face_colab.ipynb` | Mặt | `resnet50_gray` |
| `notebooks/train_audio_colab.ipynb` | Tiếng | `cnn_mel_4blocks` |

## 1. Chuẩn bị dữ liệu (1 lần)

Bộ HQ nằm trong `data/processed/` + `data/splits/`. Để đưa lên Colab:

```bash
# Trên máy local — nén 2 thư mục (giữ nguyên cấu trúc)
cd E:/DAKHDL
7z a DAKHDL_data.7z data/processed data/splits
```

Upload `DAKHDL_data.7z` lên Google Drive tại thư mục `MyDrive/DAKHDL/` rồi giải nén trong Drive (hoặc giữ file `.7z` và giải nén trong notebook).

> 💡 Dung lượng: `data/processed/` ~27 GB. Nếu Drive còn chỗ, giải nén luôn trong Drive rồi notebook copy thẳng.
> Nếu không đủ chỗ: chỉ cần `data/splits/` + `data/processed/face_10k/` (mặt) hoặc `data/processed/audio_wav_10k/` (tiếng).

## 2. Chạy trên Colab

1. Mở <https://colab.research.google.com/> → **Runtime → Change runtime type → GPU → T4**
2. Upload notebook từ `notebooks/`
3. Sửa ô **CẤU HÌNH** (ô 3):

```python
MODE = "drive"          # "auto" | "drive" | "kaggle"
VARIANT = "resnet50_gray"
EPOCHS = 30
BATCH_SIZE = 64
RESUME = False          # True nếu session trước bị ngắt
```

4. **Runtime → Run all**
5. Ô **Xuất kết quả** sẽ tải về: `best.pt`, `metrics.json`, `report.html`, các ảnh PNG

## 3. Ba chế độ dữ liệu

| MODE | Cách hoạt động | Thời gian |
|---|---|---|
| `drive` | Copy `data/processed/` + `data/splits/` từ Drive | ~2–5 phút (copy 27 GB) |
| `kaggle` | Tải FER2013 + ảnh extra từ Kaggle, build lại | ~40–60 phút (mặt) / ~60–90 phút (tiếng) |
| `auto` | Thử Drive trước, không có thì chuyển Kaggle | tuỳ |

`MODE="kaggle"` cần Kaggle API key: dán JSON vào biến `KAGGLE_JSON` trong ô chuẩn bị dữ liệu.

## 4. Cấu trúc notebook (13 ô)

| Ô | Nội dung |
|---|---|
| 0 | Chuẩn bị môi trường (import, `PYTHONPATH`) |
| 1 | Clone repo + mount Drive + hàm copy dữ liệu |
| 2 | Cài thư viện |
| 3 | Kiểm tra GPU (tên GPU, VRAM) |
| 4 | **CẤU HÌNH** — sửa ở đây |
| 5 | Chuẩn bị dữ liệu (theo `MODE`) |
| 6 | Kiểm tra split (số mẫu/lớp + file tồn tại; audio thêm check leak speaker) |
| 7 | Train (30 epoch, early stopping patience 7) |
| 8 | Đánh giá val/test (accuracy, F1, confusion, latency, error analysis) |
| 9 | Sinh `report.html` offline 100% |
| 10 | Biểu đồ bổ sung (per-class F1, loss curve) |
| 11 | Lưu Drive + tải về máy |
| 12 | Test nhanh trên ảnh/WAV bạn upload |

## 5. Biến thể model

**Mặt** (đổi `VARIANT`):

| Variant | Ghi chú |
|---|---|
| `resnet50_gray` | ResNet-50 pretrained, mặc định |
| `resnet50_gray_nopretrain` | Không pretrained — nhanh hơn, thường kém hơn |
| `efficientnet_b0_gray` | Nhẹ, train nhanh |
| `efficientnet_b2_gray` | Nặng hơn B0, accuracy cao hơn |
| `vit_small_gray` | ViT — nên giảm `LR` còn `1e-4` |

**Tiếng** (đổi `VARIANT`):

| Variant | Input | Ghi chú |
|---|---|---|
| `cnn_mel_4blocks` | Mel 128×128 | Mặc định, nhanh |
| `bilstm_mel` | Mel 128×128 | Thêm lớp BiLSTM |
| `wav2vec2_base` | Waveform thô | ~94M tham số — giảm `BATCH_SIZE` còn 8–16 |
| `wav2vec2_base_finetune` | Waveform thô | Đóng băng feature extractor |

> ⚠️ Wav2Vec2 dùng **waveform thô 1 giây**, không qua mel. Trainer tự chọn mode theo variant (`RAW_WAVEFORM_VARIANTS`).

## 6. Chống mất khi Colab ngắt session

| Cơ chế | Cách dùng |
|---|---|
| Checkpoint mỗi epoch | Tự động lưu `models/checkpoints/<branch>/last.pt` (ghi atomic) |
| Copy lên Drive | Ô 11 chạy sau train; bật `SAVE_TO_DRIVE=True` |
| Resume | Đặt `RESUME=True` → trainer load model + optimizer + scheduler + epoch, tiếp tục |
| Artifact mỗi epoch | `metrics.json` + `plots/loss_curve.png` ghi lại sau mỗi epoch |

### Quy trình resume

```python
# Ô 11 đã copy checkpoint lên Drive. Sau khi bị ngắt:
# 1. Chạy lại từ ô 4 (clone + mount + copy data)
# 2. Ô 3: RESUME = True
# 3. Ô 7 tự copy last.pt từ Drive về models/checkpoints/ rồi train tiếp
```

## 7. Kiểm tra trước khi đẩy lên Colab

```bash
python scripts/build_colab_notebooks.py    # sinh lại notebook từ template
python scripts/check_notebooks.py          # JSON hợp lệ + syntax mọi code cell
python scripts/check_notebooks_exec.py     # mô phỏng chạy từng ô (mock google.colab)
python scripts/check_e2e_both.py           # train 1 epoch → eval → report.html (thật)
```

`check_notebooks_exec.py` mock `google.colab` (drive.mount, files.upload/download) và chạy thật từng ô — phát hiện lỗi `NameError`, thiếu import, sai đường dẫn.

## 8. Lỗi thường gặp trên Colab

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `CUDA khả dụng: False` | Chưa bật GPU | Runtime → Change runtime type → T4 GPU |
| `FileNotFoundError: results/...` | Ô đánh giá chưa chạy | Chạy đúng thứ tự ô 4 → 12 |
| `OutOfMemoryError` | Batch quá lớn | Giảm `BATCH_SIZE` (mặt 64→32, tiếng 32→16, wav2vec2 16→8) |
| `RuntimeError: DataLoader worker` | `num_workers` quá cao | Colab đã đặt `num_workers=2`; nếu lỗi thì đặt 0 |
| Tải dữ liệu lâu | `MODE="kaggle"` | Chuyển `MODE="drive"` |
| Colab ngắt giữa chừng | Hết quota GPU | `RESUME=True` ở lần chạy sau |
| `No such file: models/checkpoints/.../best.pt` | Train chưa xong | Kiểm tra ô 7 đã chạy chưa |
| `ModuleNotFoundError: No module named 'src'` | Ô import `src.*` chạy **trước** ô clone repo → thư mục repo chưa có trong `sys.path` | Đã sửa: ô clone repo nằm ngay sau ô 0 (setup), và mọi ô import `src.*` đều có khối tự thêm repo vào `sys.path`. Nếu tự chạy lẻ: chạy ô 0 + ô 1 trước, hoặc chạy `%cd /content/DAKHDL` |

## 9. Sinh lại notebook sau khi sửa code

Notebook được **sinh từ script** để không lệch với code repo:

```bash
python scripts/build_colab_notebooks.py
```

Nguồn template: `scripts/build_colab_notebooks.py` (biến `FACE_CELLS`, `AUDIO_CELLS`, các `CELL_*` dùng chung).

> ⚠️ **Không sửa trực tiếp file `.ipynb`** — sửa trong script rồi sinh lại, nếu không lần build sau sẽ mất thay đổi.
