# Dữ liệu Emotion Fusion

> Thang cảm xúc chuẩn: **7 lớp** (angry, disgust, fear, happy, sad, surprise, neutral).
> Nhãn 0–6: `0 angry`, `1 disgust`, `2 fear`, `3 happy`, `4 sad`, `5 surprise`, `6 neutral`.

## 1. Quy ước thư mục
- `data/raw/` (gitignore): đặt `fer2013.csv` và thư mục `audio/*.wav` tại đây, không sửa trực tiếp.
- `data/raw/crema/AudioWAV/` (gitignore, khuyến nghị): thêm 7.442 file WAV CREMA-D (91 speaker) để tăng đa dạng giọng nói. Tải bằng `python -m src.data.download_cremad` hoặc thủ công từ [Kaggle ejlok1/cremad](https://www.kaggle.com/datasets/ejlok1/cremad).
- `data/raw/asvp/{Audio,Bonus}/actor_X/*.wav` (gitignore, khuyến nghị): thêm ASVP-ESD bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` (giữ 12.227 file thuộc 6/13 mã khớp thang 7 lớp) để bù `surprise` (5) từ 192 lên 1.778 mẫu. Xem `src/data/download_asvp.py`.
- `data/processed/face/` + `data/processed/audio/` (gitignore): output đã xử lý 48x48 và mel 128x128.
- `data/splits/` (gitignore): file `*_train/val/test.csv`, seed 42, audio split theo speaker. Cột audio: `filepath,speaker,label,source` (`source` là `ravdess`, `crema` hoặc `asvp`). Cột face (FER2013): `label,pixels,Usage`.
- `data/processed/demo/` (được commit): ảnh PNG + WAV mẫu nhẹ dưới 5 MB để demo 1 lệnh.

## 2. Số liệu thực tế theo checkpoint đã train

> ⚠️ **Quan trọng:** 2 nhánh dùng **hai bộ dữ liệu khác nhau**. Số liệu dưới đây lấy từ `results/runs/*/data_summary.json` (nguồn sự thật), **không** phải số liệu FER2013 gốc.

### Nhánh mặt — `results/runs/20261202-055803/data_summary.json`

Tập **cân bằng 1.500 ảnh/lớp** (từ bộ `face_10k` đã lọc về 7 lớp), ảnh xám 48×48:

| Tập | Số lượng | Mỗi lớp |
|---|---|---|
| train | 49.000 | 7.000 |
| val | 10.500 | 1.500 |
| test | 10.500 | 1.500 |

- Nguồn: bộ ảnh 10 lớp đã lọc còn 7 lớp cơ bản → **cân bằng hoàn toàn**, không còn mất cân bằng lớp như FER2013 gốc.
- Chuẩn hóa: mean **0,4597**, std **0,2667** (lấy từ checkpoint, không dùng 0,5).
- Chuỗi tạo splits: `scripts/prepare_data10k.py` (quét `data/processed/face_10k/{train,val,test}/*/` → `face_*.csv`).

### Nhánh tiếng — `results/runs/20261117-063812/data_summary.json`

Tập **không cân bằng** (giữ nguyên phân bố tự nhiên của 3 nguồn), 21.109 WAV, 246 speaker:

| Lớp | Train | Val | Test | Tổng |
|---|---|---|---|---|
| angry (0) | 1.949 | 443 | 524 | 2.916 |
| disgust (1) | 988 | 208 | 267 | 1.463 |
| fear (2) | 1.778 | 431 | 434 | 2.643 |
| happy (3) | 2.063 | 570 | 698 | 3.331 |
| sad (4) | 3.083 | 620 | 454 | 4.157 |
| surprise (5) | 1.177 | 298 | 303 | 1.778 |
| neutral (6) | 2.056 | 446 | 471 | 2.973 |
| **Tổng** | **14.457** | **3.200** | **3.452** | **21.109** |

- Nguồn: RAVDESS (1.440 WAV, 24 speaker) + CREMA-D (7.442 WAV, 91 speaker) + ASVP-ESD (12.227 WAV).
- Split theo **speaker** (172 train / 36 val / 38 test) → không leakage speaker.
- Chuẩn hóa: mean **-58,3231**, std **21,0296** (lấy từ checkpoint).

## 3. Bảng phân bố nguồn (nhánh tiếng)
- Train: 8.447 asvp + 4.990 crema + 1.020 ravdess
- Val: 1.916 asvp + 984 crema + 300 ravdess
- Test: 1.864 asvp + 1.468 crema + 120 ravdess

## 4. Cách tạo lại splits
```bash
# FER2013 + RAVDESS (+ CREMA-D, ASVP-ESD nếu có) — chuẩn skill
python -m src.data.download_cremad
python -m src.data.download_asvp
python -m src.data.make_splits

# Bộ 10 lớp (đã lọc về 7 lớp) — nguồn của checkpoint mặt
python scripts/prepare_data10k.py --root <data_root>
```

## 4b. Quy ước Mel-spectrogram (bắt buộc dùng chung)

> ✅ **Đã chuẩn hóa 2026-12-04 (D-19).** Tất cả đường sinh mel trong repo giờ gọi **chung một hàm canonical**: `src/data/mel.py::wav_sang_mel_128()`.

| Đường sinh mel | Thư viện | min dB | Trạng thái |
|---|---|---|---|
| `src/data/mel.py` (**canonical**) | librosa, `n_fft=2048`, `hop=512` | **-80,0** | ✅ nguồn sự thật duy nhất |
| `src/data/make_processed.py` | → gọi canonical | -80,0 | ✅ nguồn tạo 21.109 mel của checkpoint |
| `web/src/utils/melSpectrogram128.ts` | librosa, `n_fft=2048`, `hop=512` | -80,0 | ✅ khớp tuyệt đối (`max_abs_diff = 0.000000`) |
| `scripts/prepare_datviet.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (trước: torchaudio -61,9) |
| `scripts/prepare_data10k.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (trước: torchaudio -61,9) |
| `src/demo/realtime_app.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (trước: torchaudio, lệch 18,7 dB) |
| `src/demo/emotion_predictor.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (trước: torchaudio, lệch 18,7 dB) |
| `src/demo/__main__.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (gọi librosa rời rạc) |
| `src/data/audio_dataset.py` | → gọi canonical | -80,0 | ✅ **đã sửa** (gọi librosa rời rạc) |
| `src/data/build_mel_cache.py` | → mel canonical `n_fft=2048`, `hop=512` | -80,0 | ✅ **đã sửa 2026-12-04** (sau gộp `origin/main`: file từ remote dùng `n_fft=1024` → lệch checkpoint) |

**Chi tiết lỗi đã sửa:**
- `scripts/prepare_datviet.py` + `prepare_data10k.py` dùng **torchaudio** `MelSpectrogram(n_fft=1024)` + `AmplitudeToDB(top_db=80)` → min **-61,9 dB**, lệch chuẩn.
- `src/demo/realtime_app.py` + `emotion_predictor.py` dùng **torchaudio** `n_fft=1024` + `AmplitudeToDB` (mặc định `ref=1.0`, **không** phải `ref=max`) → giá trị max là **+18 dB** thay vì **0 dB**, lệch trung bình **18,7 dB**, cực đại **66 dB** so với checkpoint → **accuracy realtime suy giảm âm thầm**.

**Quy tắc:**
- Không được gọi `librosa`/`torchaudio` trực tiếp để tạo mel — luôn gọi `src/data/mel.py`.
- Test chống tái phát: `tests/unit/test_mel_standard.py` (11 test) — kiểm tra khớp **tuyệt đối** với cách tính gốc của checkpoint, với web client, và với từng đường trong repo.
- `requirements.txt` phải có `librosa` (trước đó thiếu → cài từ scratch sẽ crash `make_processed.py`).
- Chuẩn hóa sau đó là **toàn cục theo tập train** (mean -58,3231 / std 21,0296), không phải theo từng mẫu.

## 5. Ghi chú
> Ảnh bổ sung cho 3 lớp mở rộng (`affectnet_face/`, `face_extra/`) đã được loại khỏi thiết kế — xem `docs/decisions.md` (D-13, 2026-12-04).
>
> `docs/eda.md` mô tả phân tích FER2013 gốc (35.887 mẫu, mất cân bằng lớp) — đó là **EDA gốc**, không phải tập dùng để train checkpoint hiện tại.
