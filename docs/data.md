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

> ⚠️ **Có 2 quy ước mel khác nhau trong repo — dùng sai là mô hình hỏng âm thầm.** Kiểm chứng 2026-12-04 trên `data/processed/demo/voice_01_label6.wav`:

| Nguồn | Cách tính | Min dB | Dùng cho checkpoint? |
|---|---|---|---|
| `src/data/make_processed.py` | `librosa.feature.melspectrogram(n_mels=128)` + `librosa.power_to_db(ref=np.max)` | **-80,0** | ✅ **CÓ** — nguồn tạo ra 21.109 mel của checkpoint audio |
| Web client `web/src/utils/melSpectrogram128.ts` | librosa, `n_fft=2048`, `hop=512`, `top_db=80` | **-80,0** | ✅ khớp tuyệt đối với dòng trên (`max_abs_diff = 0.000000`) |
| `scripts/prepare_data10k.py` (qua `scripts/prepare_datviet.py`) | `torchaudio.MelSpectrogram` + `AmplitudeToDB(top_db=80)` | **-61,9** | ❌ **KHÔNG** — lệch quy ước |

- Đường `prepare_data10k.py --include-audio` chỉ dùng cho bộ `audio_wav_10k` thử nghiệm, **không** phải nguồn của checkpoint audio.
- Khi sinh lại mel cho nhánh tiếng, dùng `python -m src.data.make_processed --audio-only`.
- Chuẩn hóa sau đó là **toàn cục theo tập train** (mean -58,3231 / std 21,0296), không phải theo từng mẫu.

## 5. Ghi chú
> Ảnh bổ sung cho 3 lớp mở rộng (`affectnet_face/`, `face_extra/`) đã được loại khỏi thiết kế — xem `docs/decisions.md` (D-13, 2026-12-04).
>
> `docs/eda.md` mô tả phân tích FER2013 gốc (35.887 mẫu, mất cân bằng lớp) — đó là **EDA gốc**, không phải tập dùng để train checkpoint hiện tại.
