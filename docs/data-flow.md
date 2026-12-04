# Luồng dữ liệu Emotion Fusion

> Thang cảm xúc chuẩn: **7 lớp**.

## Mặt (FER2013)
`data/raw/fer2013.csv` → parse pixel 2304 số → ảnh 48x48 → `data/processed/face/` (PNG) → `data/splits/face_{train,val,test}.csv` (giữ cột `Usage` gốc của FER2013, seed 42) → `FaceDataset → {image [1,48,48], label 0-6}`.

Tiền xử lý: resize 48x48 (giữ nguyên), normalize mean 0,5 std 0,5. Augment chỉ train: flip ngang, xoay ±10 độ, brightness/contrast nhẹ (Albumentations).

Tổng: **35.887 mẫu 7 lớp** — train 28.709 / val 3.589 / test 3.589.

> Bước gộp ảnh extra cho 3 lớp mới đã bị loại khỏi thiết kế (xem `docs/decisions.md` D-13).

## Tiếng (RAVDESS + CREMA-D + ASVP-ESD)
`data/raw/audio/*.wav` (RAVDESS, 1.440 file, 24 speaker) + `data/raw/crema/AudioWAV/*.wav` (CREMA-D, 7.442 file, 91 speaker, nếu có) + `data/raw/asvp/{Audio,Bonus}/actor_X/*.wav` (ASVP-ESD bản Kaggle, tới 13.964 WAV, giữ 12.227 thuộc 6/13 mã khớp thang 7 lớp) → resample 16 kHz mono → cắt/pad 4 giây → Mel-spectrogram 128 mel × 128 khung → log-mel normalize → `data/processed/audio/` (npy) → `data/splits/audio_{train,val,test}.csv` (gộp 3 nguồn, split theo speaker, seed 42) → `data/splits/audio_*_proc.csv` → `AudioDataset → {mel [1,128,128], label 0-6}`.

Nhãn tiếng 0–6 giống hệt nhánh mặt: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6).

Augment chỉ train: time mask + freq mask (SpecAugment), thêm nhiễu trắng nhẹ.

Tổng: **21.109 mẫu** — train 14.457 (172 speaker) / val 3.200 (36 speaker) / test 3.452 (38 speaker), không leakage speaker.

## Train → Eval → Report
`processed + splits` → train riêng từng nhánh → `models/checkpoints/` → best theo F1 val → eval test → `results/runs/<ts>/{results.json, plots/, report.html}`. Demo đọc checkpoint tốt nhất, chạy trên `data/processed/demo/` → `results/demo/<ts>/{index.html, metrics.json}`.
