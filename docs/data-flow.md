# Luồng dữ liệu Emotion Fusion

> Thang cảm xúc chuẩn: **7 lớp** (angry, disgust, fear, happy, sad, surprise, neutral).

## Mặt — tập cân bằng 10k (nguồn của checkpoint hiện tại)
`data/processed/face_10k/{train,val,test}/{00..09}/*.png` → lọc còn 7 lớp cơ bản → `scripts/prepare_data10k.py` → `data/splits/face_{train,val,test}.csv` (cột `image_path,label`) → `FaceDataset → {image [1,48,48], label 0-6}`.

- Tổng: **49.000 train / 10.500 val / 10.500 test** — cân bằng **1.500 ảnh/lớp** ở val & test, **7.000/lớp** ở train.
- Tiền xử lý: ảnh xám 48×48, normalize theo mean **0,4597** std **0,2667** (lấy từ checkpoint).
- Augment chỉ train: flip ngang, xoay ±10 độ, brightness/contrast nhẹ (Albumentations) + random erasing.

> ℹ️ FER2013 gốc (35.887 mẫu, giữ cột `Usage`) vẫn là **nguồn EDA** và là nguồn dữ liệu chuẩn của skill — xem `docs/eda.md`. Checkpoint đang dùng bộ cân bằng 10k.

## Tiếng — RAVDESS + CREMA-D + ASVP-ESD (nguồn của checkpoint hiện tại)
`data/raw/audio/*.wav` (RAVDESS, 1.440 file, 24 speaker) + `data/raw/crema/AudioWAV/*.wav` (CREMA-D, 7.442 file, 91 speaker) + `data/raw/asvp/{Audio,Bonus}/actor_X/*.wav` (ASVP-ESD bản Kaggle, giữ 12.227 thuộc 6/13 mã khớp thang 7 lớp) → resample 16 kHz mono → cắt/pad 4 giây → Mel-spectrogram 128 mel × 128 khung → log-mel normalize → `data/processed/audio/` (npy) → `data/splits/audio_{train,val,test}.csv` (gộp 3 nguồn, split theo speaker, seed 42) → `data/splits/audio_*_proc.csv` → `AudioDataset → {mel [1,128,128], label 0-6}`.

Nhãn tiếng 0–6 giống hệt nhánh mặt: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6).

- Tổng: **21.109 mẫu** — train 14.457 (172 speaker) / val 3.200 (36) / test 3.452 (38), không leakage speaker.
- Chuẩn hóa: mean **-58,3231** std **21,0296** (lấy từ checkpoint).
- Augment chỉ train: time mask + freq mask (SpecAugment), thêm nhiễu trắng nhẹ.

## Train → Eval → Report → Demo
```
data/processed + data/splits
  → src/training/train_cli.py (trainer_legacy.py)     → results/runs/<ts>/{results.json, epochs.csv, per_class.csv, params.csv, steps.csv, plots/, tb/}
  → src/evaluation/__main__.py                        → results/runs/<ts>/metrics.json
  → src/evaluation/visualize.py                       → results/runs/<ts>/plots/*.png
  → src/evaluation/visualize_html.py                  → results/runs/<ts>/report.html
  → src/demo/__main__.py                               → results/demo/<ts>/{result.json, index.html}
```

| Bước | Lệnh | Output |
|---|---|---|
| Train | `python -m src.training.train_cli --config configs/face.yaml --set data_root=<root>` | `results/runs/<ts>/results.json` |
| Eval | `python -m src.evaluation --face-ckpt <ckpt> --audio-ckpt <ckpt>` | `results/runs/<ts>/metrics.json` |
| Visualize | `python -m src.evaluation.visualize --run-dir results/runs/<ts>` | `plots/*.png` + `report.html` |
| Demo | `python -m src.demo --image <png> --audio <wav> --face-ckpt <ckpt> --audio-ckpt <ckpt>` | `results/demo/<ts>/{result.json, index.html}` |

> Demo đọc checkpoint tốt nhất, chạy trên `data/processed/demo/`.
>
> ⚠️ `results.json` (output của trainer) và `metrics.json` (output của bước EVAL) là **2 file khác nhau, 2 schema khác nhau**. `visualize_html.load_metrics()` đọc `metrics.json` trước, fallback `results.json`.
