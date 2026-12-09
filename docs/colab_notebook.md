# Notebook Colab — Hướng dẫn train 2 nhánh trên Google Colab T4

> 2 notebook `.ipynb` **sinh từ script** để không bao giờ lệch với code repo:
>
> | File | Nhánh | Nội dung |
> |---|---|---|
> | `notebooks/tune_face_colab.ipynb` | Mặt | baseline → tuning → chọn model tốt nhất → train final → eval |
> | `notebooks/tune_audio_colab.ipynb` | Tiếng | như trên + cache mel `.npy` (tăng tốc ~60 lần) |
>
> Tối ưu hiệu năng T4: **`docs/colab_t4.md`** (giải thích từng tối ưu + cơ sở kỹ thuật).

---

## 1. Quy trình tổng quan

```
Baseline (40 ep, patience 10)
   ↓
Tuning: 4 siêu tham số × 4 giá trị (grid search, 256 tổ hợp), 15 epoch/trial
   ↓  chọn theo val_f1_macro
Báo cáo tuning (7 biểu đồ + tuning_report.html offline)
   ↓
So sánh model variant (hiện 1 variant/nhánh × 5 epoch) → xác nhận model thắng
   ↓
Train final (60 epoch, patience 15) với cấu hình + model thắng
   ↓
Đánh giá val/test → report.html offline
   ↓
Lưu Drive + tải về máy
```

## 2. Cách chạy

1. Mở <https://colab.research.google.com/> → **Runtime → Change runtime type → GPU → T4**
2. Upload notebook từ `notebooks/` (hoặc mở trực tiếp từ GitHub)
3. Sửa ô **CẤU HÌNH** (ô 3) nếu cần
4. **Runtime → Run all**

> 💡 Dữ liệu tải **tự động** từ Google Drive: file `data.7z`
> (ID `1KjE-KHDtUyUiZhSKDv-ULnTWt72LVxCo`) qua `gdown`, tự giải nén 7z,
> tự dò thư mục gốc và kiểm tra split.

### 2.0 Bộ dữ liệu 2 notebook dùng (đều 7 lớp — khớp `num_classes: 7`)

| Notebook | Train | Val | Test |
|---|---|---|---|
| `tune_face_colab.ipynb` | `data/splits/face_hq_train.csv` | `face_hq_val.csv` | `face_hq_test.csv` |
| `tune_audio_colab.ipynb` | `data/splits/audio_wav_hq_train.csv` | `audio_wav_hq_val.csv` | `audio_wav_hq_test.csv` |

> ⚠️ **Không dùng bộ `audio_wav_10k_*` / `face_10k_*`** — bộ đó có **10 lớp**
> (label 0–9: thêm `contempt/boredom/excited`) trong khi model chỉ có 7 đầu ra.
> Dùng bộ 10k sẽ bị lọc mất ~30% mẫu (lớp ≥ 7) hoặc gây `IndexError`.
> Chi tiết: `docs/decisions.md` **D-23**.

### 2.1 Chuẩn bị `data.7z` (bắt buộc)

Bộ dữ liệu **không nằm trong git** (`data/splits/` + `data/processed/` bị `.gitignore`
vì ~27 GB). Notebook cần archive này để chạy.

**Cấu trúc `data.7z` phải có** (giải nén ra sẽ có `data/` ở cấp trên cùng):

```
data.7z
├── data/
│   ├── splits/       ← audio_wav_hq_{train,val,test}.csv, face_hq_*.csv
│   └── processed/    ← audio_wav_10k/{train,val,test}/*.wav, face_10k/
```

**Cách 1 — tự upload lên Colab (nhanh nhất, khuyến nghị):**

```python
# Chạy ô này TRƯỚC khi chạy "Runtime → Run all"
from google.colab import files
uploaded = files.upload()          # chọn data.7z trên máy
print(uploaded)
```

Rồi chuyển file về đúng chỗ notebook tìm:

```bash
!mkdir -p /content/data_archive
!mv "<tên file bạn vừa upload>" /content/data_archive/data.7z
!ls -lh /content/data_archive/data.7z
```

> Ô **"Tải data.7z + giải nén"** sẽ tự thấy file này và **bỏ qua bước tải từ Drive**
> (in ra `✅ data.7z có sẵn (…) — bỏ qua tải`).

**Cách 2 — để notebook tự tải từ Drive:**

Cần link Drive được chia sẻ "Bất kỳ ai có đường dẫn". Nếu file > 100 MB,
Drive trả về trang *"Virus scan warning"* — notebook đã tự xử lý (lấy confirm token).

**Cách 3 — chỉ định đường dẫn khác:**

```python
import os
os.environ["DATA_7Z"] = "/content/ten_file_khac/data.7z"
```

### 2.1.1 Đóng gói `data.7z` từ máy local

```bash
cd E:/DAKHDL
python scripts/build_data_archive.py            # nén tối đa (file nhỏ hơn, chậm hơn)
python scripts/build_data_archive.py --fast     # nén nhanh (khuyến nghị: ~15-25 phút)
```

Kết quả: `E:/DAKHDL_data.7z` (ở cấp trên repo) chứa đúng
`data/splits/` + `data/processed/{audio_wav_10k,face_10k}/`.
Upload file này lên Google Drive, rồi dùng **Cách 1** hoặc **Cách 2** ở trên.

> ⚠️ Không đưa `data/processed/audio_mel_cache/` vào archive — cache mel được
> notebook tự tính lại (và nếu đã có sẵn thì bỏ qua, xem ô "Cache mel").

### 2.2 Kiểm tra archive trước khi tốn 4 GB

```bash
7z l /content/data_archive/data.7z | head -30
```

Phải thấy `data/splits/*.csv` và `data/processed/`. Nếu không có → archive sai phiên bản,
phải đóng gói lại từ bộ HQ local:

```bash
cd E:/DAKHDL
7z a data.7z data/splits data/processed -x "data/processed/audio_mel_cache/*"
```

## 3. Cấu trúc notebook (17 ô)

| Ô | Nội dung |
|---|---|
| 0 | Chuẩn bị môi trường (import, `sys.path`) |
| 1 | Cài thư viện (`pip install`) |
| 2 | Kiểm tra GPU (tên, VRAM, CUDA) |
| 3 | **CẤU HÌNH** — sửa ở đây |
| 4 | **TỐI ƯU CÔNG SUẤT T4** — tự chọn batch size + num_workers |
| 5 | Clone repo (`git clone` / `git pull`) |
| 6 | Tải `data.7z` từ Drive + giải nén 7z |
| 7 | Kiểm tra dữ liệu (số mẫu/lớp + check leak speaker cho tiếng) |
| 8 | *[Tiếng]* Cache mel `.npy` |
| 9 | **Baseline** — 40 epoch, patience 10 |
| 10 | **Tuning** — grid search 4 HP × 4 giá trị = 256 tổ hợp, 15 epoch/trial |
| 11 | Báo cáo tuning (7 biểu đồ + HTML) |
| 12 | So sánh model variant → **model tốt nhất** |
| 13 | **Train final** — 60 epoch, patience 15 |
| 14 | Đánh giá val/test + `report.html` |
| 15 | Biểu đồ quan sát quá trình train |
| 16 | Lưu Drive + tải về máy |

## 4. Tham số cấu hình (ô 3)

```python
BRANCH = "face"           # face | audio
TUNING_VARIANT = "resnet18_gray"   # mặt; nhánh tiếng dùng "cnn_mel_4blocks"
N_TRIALS = 30             # 30 trial mặt / 20 trial tiếng
TRIAL_EPOCHS = 20         # epoch mỗi trial (yêu cầu đề tài)
TRIAL_PATIENCE = 10
COMPARE_VARIANTS = True
VARIANT_EPOCHS = 5        # epoch ngắn cho mỗi variant
FINAL_EPOCHS = 40         # yêu cầu đề tài
FINAL_PATIENCE = 10       # dừng nếu 10 epoch không cải thiện
BATCH_SIZE = 64           # ô 4 sẽ tự chọn nếu chưa sửa
NUM_WORKERS = 2           # Colab chỉ có 2 vCPU
SEED = 42
SAVE_TO_DRIVE = True
```

## 5. Biến thể model

> **2026-12-07**: đã xoá 5 file model phụ — hệ thống chỉ còn **2 model duy nhất**.
> Tuning chạy trên chính 2 model đã train (không đổi kiến trúc).

**Mặt** (`TUNING_VARIANT`):

| Variant | Ghi chú |
|---|---|
| `resnet18_gray` | ResNet-18 1 kênh pretrained — **variant duy nhất**, mặc định |

**Tiếng** (`TUNING_VARIANT`):

| Variant | Input | Ghi chú |
|---|---|---|
| `cnn_mel_4blocks` | Mel 128×128 | VGG-style 4 khối — **variant duy nhất**, mặc định |

> ⚠️ Không còn variant waveform thô (`wav2vec2_*`) — `RAW_WAVEFORM_VARIANTS` giờ rỗng.

## 6. Chống mất khi Colab ngắt session

| Cơ chế | Cách dùng |
|---|---|
| Checkpoint mỗi epoch | `results/runs/<run>/ckpt/last.pt` (ghi **atomic** — file tạm rồi `replace`) |
| Artifact mỗi epoch | `metrics.json` + `plots/loss_curve.png` ghi lại sau **mỗi** epoch |
| Resume tuning | Ô 10 luôn có `--resume-trials` → chạy lại là bỏ qua trial đã xong |
| Copy lên Drive | Ô 16 chạy sau train; bật `SAVE_TO_DRIVE=True` |

> 💡 **Quan trọng:** nếu Colab bị ngắt giữa lúc tuning, **chạy lại ô 10**
> (không cần chạy lại từ đầu) — `trials.csv` được đọc lại và trial đã hoàn
> thành được bỏ qua.

## 7. Kiểm tra trước khi đẩy lên Colab

```bash
python scripts/build_tuning_notebooks.py     # sinh lại notebook từ template
python scripts/check_notebooks.py            # JSON hợp lệ + syntax mọi code cell
python scripts/check_tuning_notebooks_exec.py # mô phỏng chạy từng ô (mock google.colab)
python scripts/check_colab_perf_cell.py      # chạy riêng ô "Tối ưu công suất" (nhanh, không train)
python scripts/check_colab_data_cell.py      # kiểm tra logic tìm data.7z (nhanh, không tải 4 GB)
python scripts/check_audio_perf_cells.py     # kiểm tra ô tối ưu T4 + ô cache mel
python scripts/check_e2e_both.py             # train 1 epoch → eval → report.html (thật)
python -m pytest tests/unit -q               # unit test
```

`check_tuning_notebooks_exec.py` mock `google.colab` (drive.mount, files.upload/download)
và chạy thật từng ô — phát hiện `NameError`, thiếu import, sai đường dẫn.
Hai script `check_colab_*_cell.py` chạy **nhanh** (vài giây) vì không train thật —
dùng để kiểm tra ô tối ưu công suất và ô tải data trước khi đẩy lên Colab.

> ⚠️ `check_tuning_notebooks_exec.py` chạy **train thật** (30 trial) nên mất **30–60 phút**.
> Khi cần kiểm tra nhanh thì dùng `check_colab_perf_cell.py`.

## 8. Lỗi thường gặp trên Colab

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `CUDA khả dụng: False` | Chưa bật GPU | Runtime → Change runtime type → T4 GPU |
| `OutOfMemoryError` | Batch quá lớn | Giảm `BATCH_SIZE` (mặt 64→32, tiếng 32→16, wav2vec2 16→8); ô 4 đã tự đo nên thường không xảy ra |
| `RuntimeError: DataLoader worker` | `num_workers` quá cao | Colab chỉ có 2 vCPU → đặt `NUM_WORKERS = 1` hoặc `0` |
| `FileNotFoundError: data.7z` | Drive chặn tải | Ô 6 tự fallback sang `uc?export=download`; nếu vẫn lỗi thì tải file lên Drive bằng tay rồi chạy lại |
| `No such file: best_config.json` | Ô 10 chưa xong | Chạy lại ô 10 (resume được) |
| `ModuleNotFoundError: No module named 'src'` | Ô import `src.*` chạy trước ô clone repo | Đã sửa: ô clone nằm ở ô 5, mọi ô import `src.*` đều tự thêm repo vào `sys.path`. Nếu chạy lẻ: chạy ô 0 + ô 5 trước |
| `❌ Thiếu data/splits/audio_wav_hq_train.csv` | `data.7z` chưa giải nén, hoặc archive không chứa bộ HQ | Xem mục **2.1**: upload `data.7z` lên `/content/data_archive/data.7z` rồi chạy lại ô tải data. Kiểm tra cấu trúc: `7z l /content/data_archive/data.7z` |
| `TypeError: report_perf() got an unexpected keyword argument 'num_workers'` | Bản `src/training/colab_perf.py` trên repo cũ (chưa có tham số này) | `git pull` trong `/content/DAKHDL` rồi chạy lại; hoặc xoá repo và clone lại từ đầu |
| `torch.compile` lỗi | Một số phiên bản PyTorch/CUDA | Đã có fallback an toàn — train vẫn chạy, chỉ mất hiệu năng |
| `FileNotFoundError: .../data/processed/...` khi train | Manifest chứa path Windows tuyệt đối (`E:/DAKHDL/...`) | **Đã sửa** (D-23): `face_dataset.py` / `audio_dataset.py` / `build_mel_cache.py` đều resolve về đường dẫn tương đối. Nếu vẫn lỗi → repo trên Colab cũ, chạy `git pull` trong `/content/DAKHDL` |
| `IndexError: Target 7 is out of bounds` | Manifest 10 lớp + model 7 lớp | **Đã sửa** (D-23): notebook đã trỏ đúng bộ HQ 7 lớp. Nếu vẫn lỗi → repo cũ, `git pull` |
| `unrecognized arguments: --branch / --out / --ckpt` | Ô eval dùng CLI cũ | **Đã sửa** (D-23): dùng `--face-ckpt`/`--audio-ckpt` + `--*-val-csv`/`--*-test-csv`. Nếu vẫn lỗi → repo cũ, `git pull` |
| `report.html` không sinh ra | `visualize_html.py` là module thư viện, không có CLI | **Đã sửa** (D-23): dùng `python -m src.evaluation.visualize --run-dir ...` |

## 9. Sinh lại notebook sau khi sửa code

```bash
python scripts/build_tuning_notebooks.py     # sinh lại 2 notebook
python scripts/check_tuning_notebooks.py     # rà cú pháp + CLI (nhanh, không train)
python scripts/verify_colab_fixes.py         # kiểm chứng 19 điều kiện Colab (nhanh)
python scripts/check_notebooks.py
```

> ⚠️ **Không sửa tay file `.ipynb`** — mọi thay đổi phải nằm trong
> `scripts/build_tuning_notebooks.py`, nếu không sẽ bị ghi đè khi sinh lại.

### 9.1 Trạng thái kiểm chứng (2026-12-08)

| Kiểm tra | Kết quả |
|---|---|
| `python -m compileall -q src scripts` | exit 0 |
| `scripts/check_tuning_notebooks.py` | 2/2 notebook — cú pháp + CLI hợp lệ, 0 lỗi |
| `scripts/verify_colab_fixes.py` | **19/19 PASS** |
| Số tham số model | face `11.173.831`, audio `1.206.439` — **không đổi**, vẫn load được checkpoint cũ |

> 📌 **Chưa chạy train/tuning** — `results/tuning/` còn rỗng. Chạy trên Colab T4.

## 10. Liên kết

| File | Vai trò |
|---|---|
| `docs/colab_t4.md` | Giải thích từng tối ưu T4 + cơ sở kỹ thuật |
| `docs/spec_tuning.md` | Đặc tả quy trình tuning |
| `docs/training.md` | Hướng dẫn train (CLI + notebook) |
| `src/training/colab_perf.py` | Module tối ưu T4 |
| `src/data/build_mel_cache.py` | Cache mel `.npy` (nhánh tiếng) |
