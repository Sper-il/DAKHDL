# EDA — Phân tích khám phá dữ liệu Emotion-Fusion

> ⚠️ **Tài liệu lịch sử.** Các script EDA gốc vẫn còn trong repo tại `notebooks/` (`2026-11-03_eda.py`, `2026-11-03_eda_html.py`, `2026-11-03_eda_samples.py`). `results/eda/report.html` là artifact sinh từ các script đó. Script vẽ lại biểu đồ/báo cáo từ bộ HQ nằm ở `scripts/oneoff/viz_*.py` (xem `scripts/oneoff/README.md`).
>
> Dữ liệu chốt tại thời điểm EDA: FER2013 mặt 35.887 mẫu (7 lớp) + tiếng gộp 3 nguồn 21.109 WAV (1.440 RAVDESS + 7.442 CREMA-D + 12.227 ASVP-ESD, 246 speaker), seed 42.

> ⚠️ **Phạm vi của tài liệu này:** đây là **EDA trên FER2013 gốc** (nguồn dữ liệu chuẩn của skill) + nhánh tiếng. **Checkpoint nhánh mặt hiện tại KHÔNG train trên FER2013 35.887 mẫu** mà trên bộ cân bằng 10k (49.000/10.500/10.500) — xem `docs/data.md` mục 2. Vì vậy nhận xét "mất cân bằng lớp" dưới đây **không áp dụng** cho checkpoint đang dùng (bộ 10k đã cân bằng tuyệt đối 1.500/lớp).

## 1. Nhánh mặt (FER2013, ảnh xám 48x48)
FER2013 gốc: 35.887 mẫu, giữ cột `Usage` gốc: train 28.709 / val 3.589 / test 3.589.

| Cảm xúc | Train | Val | Test | Nhận xét |
|---------|-------|-----|------|----------|
| angry (0) | 3.995 (13,9%) | 467 | 491 | Đủ mẫu |
| disgust (1) | 436 (1,5%) | 56 | 55 | Lớp hiếm nhất, cần weighted loss + augment |
| fear (2) | 4.097 (14,3%) | 496 | 528 | Đủ mẫu |
| happy (3) | 7.215 (25,1%) | 895 | 879 | Lớp đa số |
| sad (4) | 4.830 (16,8%) | 653 | 594 | Đủ mẫu |
| surprise (5) | 3.171 (11,0%) | 415 | 416 | Trung bình |
| neutral (6) | 4.965 (17,3%) | 607 | 626 | Đủ mẫu |

- Pixel mẫu (2.000 ảnh train): mean 129,6, std 64,6, min 0, max 255.
- Normalize đang dùng mean 0,5 std 0,5 sau khi đưa về [0,1] là hợp lý.
- Rủi ro: mất cân bằng disgust (gấp 16 lần so với happy) → bắt buộc `class weight` trong `build_loss` + báo F1 macro, không chỉ accuracy.

> Ảnh extra cho 3 lớp mở rộng (AffectNet / Student Engagement) đã bị loại khỏi thiết kế — xem `docs/decisions.md` (2026-12-04).

## 2. Nhánh tiếng (gộp RAVDESS + CREMA-D + ASVP-ESD, WAV 16 kHz mono)
Tổng 21.109 WAV (1.440 RAVDESS + 7.442 CREMA-D + 12.227 ASVP-ESD bản Kaggle, chỉ giữ 6/13 mã cảm xúc sau khi lọc theo thang 7 lớp), 246 speaker, split theo speaker, seed 42: train 172 speaker (14.457) / val 36 speaker (3.200) / test 38 speaker (3.452). Không leakage speaker (giao nhau rỗng).

| Cảm xúc | Train | Val | Test | Tổng | Nhận xét |
|---------|-------|-----|------|------|----------|
| angry (0) | 1.949 | 443 | 524 | 2.916 | Gộp 3 nguồn, đủ mẫu |
| disgust (1) | 988 | 208 | 267 | 1.463 | Gộp 3 nguồn |
| fear (2) | 1.778 | 431 | 434 | 2.643 | Gộp 3 nguồn |
| happy (3) | 2.063 | 570 | 698 | 3.331 | Gộp 3 nguồn |
| sad (4) | 3.083 | 620 | 454 | 4.157 | Lớp đa số nhánh tiếng |
| surprise (5) | 1.177 | 298 | 303 | 1.778 | Đã bù xong (trước chỉ 192, nay có thêm từ ASVP) |
| neutral (6) | 2.056 | 446 | 471 | 2.973 | Gộp 3 nguồn |

- Nguồn train: 8.447 asvp + 4.990 crema + 1.020 ravdess; val: 1.916 asvp + 984 crema + 300 ravdess; test: 1.864 asvp + 1.468 crema + 120 ravdess.
- Mẫu kiểm tra: `Actor_01/03-01-01-01-01-01-01.wav` dài 3,30 giây, đúng chuẩn 3–5 giây, pad/cắt về 4 giây rồi mel 128x128.
- Rủi ro: lớp `surprise` chỉ có ở ASVP (NonSpeech nhiều) → model có thể học "bộ nào thu âm"; đã tách kết quả theo nguồn trong `results.json` để đối chiếu. Val chỉ 36 speaker nên vẫn theo dõi F1 macro thay vì accuracy.

### 2b. Domain shift giữa 3 nguồn — nguyên nhân nhánh tiếng chưa đạt 0,70

Đây là kết quả quan trọng nhất của phân tích ngày 2026-12-04, đọc trực tiếp từ `results/runs/20261117-063812/results.json` → `splits.test.by_source`:

| Nguồn | Số mẫu test | Accuracy | Macro-F1 |
|---|---|---|---|
| ASVP-ESD | 1.563 | **70,57 %** | 69,14 % |
| CREMA-D | 1.468 | **59,26 %** | 58,95 % |
| RAVDESS | 120 | **57,50 %** | 55,54 % |

Model nhận diện tốt "giọng kiểu ASVP" nhưng kém "giọng kiểu CREMA-D/RAVDESS". Chênh lệch **13,07 điểm** giữa nguồn tốt nhất và nguồn kém nhất cho thấy đây là **domain shift do khác điều kiện thu âm**, không phải thiếu capacity.

Các yếu tố phụ trội lên:
- **CREMA-D chỉ có 6 lớp** (không có `surprise`) → lớp `surprise` của nhánh tiếng gần như **chỉ đến từ ASVP** (1.177 train / 298 val / 303 test).
- **RAVDESS chỉ 120 mẫu test** (24 speaker) → con số 57,50 % quá nhỏ để đáng tin, không nên dùng để kết luận.
- **Đặc tính âm thanh khác nhau**: ASVP chủ yếu *Speech* 4 giây cắt sẵn; CREMA-D là hậu kỳ phát âm trong studio với biểu cảm cường độ cao; RAVDESS là hậu kỳ kịch bản.

Phân bố F1 theo lớp (test, cả 3 nguồn) **rất đều — không lớp nào chết**:
`surprise` 0,704 · `happy` 0,701 · `angry` 0,690 · `neutral` 0,611 · `fear` 0,601 · `disgust` 0,591 · `sad` 0,589

→ Vấn đề là **độ lệch phân bố theo nguồn**, không phải thiếu dữ liệu một lớp cụ thể. Hướng khắc phục và thứ tự ưu tiên xem `docs/evaluation.md` mục 7d.

## 3. Kết luận cho train
- Mặt: dùng weighted cross-entropy + augment Albumentations (flip, xoay ±10 độ), monitor `val_f1_macro`.
- Tiếng: giữ split speaker hiện tại, dùng SpecAugment time/freq mask, monitor per-class, đặc biệt lớp `surprise` (chỉ có ở ASVP).
- Cả hai: input đã chuẩn (mặt `[1,48,48]`, mel `[1,128,128]`), `data/processed/audio/{train,val,test}` đủ 21.109 file `.npy` + `audio_*_proc.csv`, sẵn sàng train sanity.

## 4. Plots và báo cáo HTML (artifact lịch sử)
- `results/eda/report.html` — báo cáo EDA offline một file duy nhất (khoảng 5,1 MB, mở bằng double-click, ảnh và âm thanh nhúng base64, không cần mạng). Sinh từ `notebooks/2026-11-03_eda_html.py`; bộ script vẽ lại từ dữ liệu HQ nằm ở `scripts/oneoff/viz_report.py`.
- Mục 3 trong báo cáo là gallery 7 cảm xúc: ảnh mặt FER2013 48×48 + Mel + WAV cho từng lớp.
- File mẫu: `face_emotion_<id>_<label>.png`, `mel_emotion_<id>_<label>.png`, `audio_emotion_<id>_<label>.wav` trong `results/eda/`. Trích bằng `notebooks/2026-11-03_eda_samples.py`.
- `results/eda/face_train_dist.png`, `face_val_dist.png`, `face_test_dist.png`
- `results/eda/audio_train_dist.png`, `audio_val_dist.png`, `audio_test_dist.png`
- `results/eda/face_sample.png`, `results/eda/audio_mel_sample.png`

> ⚠️ Các file trên là **artifact đã sinh sẵn**. Muốn tái tạo biểu đồ + `report.html` từ bộ HQ thì chạy lại nhóm `scripts/oneoff/viz_plots.py` → `viz_report.py` (cần `data/splits/{face_hq,audio_wav_hq}_*.csv`); muốn sinh lại bằng notebook EDA gốc thì chạy `notebooks/2026-11-03_eda*.py`.
