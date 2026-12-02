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
Tuning: 5 siêu tham số × 5 giá trị, 20 epoch/trial
   ↓  chọn theo val_f1_macro
Báo cáo tuning (7 biểu đồ + tuning_report.html offline)
   ↓
So sánh model variant (5 variant × 5 epoch) → chọn model tốt nhất
   ↓
Train final (40 epoch, patience 10) với cấu hình + model thắng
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
| 10 | **Tuning** — random search, 20 epoch/trial |
| 11 | Báo cáo tuning (7 biểu đồ + HTML) |
| 12 | So sánh model variant → **model tốt nhất** |
| 13 | **Train final** — 40 epoch, patience 10 |
| 14 | Đánh giá val/test + `report.html` |
| 15 | Biểu đồ quan sát quá trình train |
| 16 | Lưu Drive + tải về máy |

## 4. Tham số cấu hình (ô 3)

```python
BRANCH = "face"           # face | audio
TUNING_VARIANT = "resnet50_gray"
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

**Mặt** (đổi `TUNING_VARIANT`):

| Variant | Ghi chú |
|---|---|
| `resnet50_gray` | ResNet-50 pretrained, mặc định |
| `resnet50_gray_nopretrain` | Không pretrained — nhanh hơn, thường kém hơn |
| `efficientnet_b0_gray` | Nhẹ, train nhanh |
| `efficientnet_b2_gray` | Nặng hơn B0, accuracy cao hơn |
| `vit_small_gray` | ViT — nên giảm `LR` còn `1e-4` |

**Tiếng** (đổi `TUNING_VARIANT`):

| Variant | Input | Ghi chú |
|---|---|---|
| `cnn_mel_4blocks` | Mel 128×128 | Mặc định, nhanh |
| `bilstm_mel` | Mel 128×128 | Thêm lớp BiLSTM |
| `wav2vec2_base` | Waveform thô | ~94M tham số — giảm `BATCH_SIZE` còn 8–16 |
| `wav2vec2_base_finetune` | Waveform thô | Đóng băng feature extractor |

> ⚠️ Wav2Vec2 dùng **waveform thô 1 giây**, không qua mel. Trainer tự chọn mode
> theo variant (`RAW_WAVEFORM_VARIANTS`).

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
python scripts/check_audio_perf_cells.py     # kiểm tra ô tối ưu T4 + ô cache mel
python scripts/check_e2e_both.py             # train 1 epoch → eval → report.html (thật)
python -m pytest tests/unit -q               # unit test
```

`check_tuning_notebooks_exec.py` mock `google.colab` (drive.mount, files.upload/download)
và chạy thật từng ô — phát hiện `NameError`, thiếu import, sai đường dẫn.

## 8. Lỗi thường gặp trên Colab

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `CUDA khả dụng: False` | Chưa bật GPU | Runtime → Change runtime type → T4 GPU |
| `OutOfMemoryError` | Batch quá lớn | Giảm `BATCH_SIZE` (mặt 64→32, tiếng 32→16, wav2vec2 16→8); ô 4 đã tự đo nên thường không xảy ra |
| `RuntimeError: DataLoader worker` | `num_workers` quá cao | Colab chỉ có 2 vCPU → đặt `NUM_WORKERS = 1` hoặc `0` |
| `FileNotFoundError: data.7z` | Drive chặn tải | Ô 6 tự fallback sang `uc?export=download`; nếu vẫn lỗi thì tải file lên Drive bằng tay rồi chạy lại |
| `No such file: best_config.json` | Ô 10 chưa xong | Chạy lại ô 10 (resume được) |
| `ModuleNotFoundError: No module named 'src'` | Ô import `src.*` chạy trước ô clone repo | Đã sửa: ô clone nằm ở ô 5, mọi ô import `src.*` đều tự thêm repo vào `sys.path`. Nếu chạy lẻ: chạy ô 0 + ô 5 trước |
| `torch.compile` lỗi | Một số phiên bản PyTorch/CUDA | Đã có fallback an toàn — train vẫn chạy, chỉ mất hiệu năng |

## 9. Sinh lại notebook sau khi sửa code

```bash
python scripts/build_tuning_notebooks.py
python scripts/check_notebooks.py
```

> ⚠️ **Không sửa tay file `.ipynb`** — mọi thay đổi phải nằm trong
> `scripts/build_tuning_notebooks.py`, nếu không sẽ bị ghi đè khi sinh lại.

## 10. Liên kết

| File | Vai trò |
|---|---|
| `docs/colab_t4.md` | Giải thích từng tối ưu T4 + cơ sở kỹ thuật |
| `docs/spec_tuning.md` | Đặc tả quy trình tuning |
| `docs/training.md` | Hướng dẫn train (CLI + notebook) |
| `src/training/colab_perf.py` | Module tối ưu T4 |
| `src/data/build_mel_cache.py` | Cache mel `.npy` (nhánh tiếng) |
