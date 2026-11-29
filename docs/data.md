# Dữ liệu Emotion Fusion

## Cấu trúc `data/` sau khi dọn (tổng ~27,6 GB, xoá 40,46 GB thừa)
- `data/processed/face_10k/` — 100.000 ảnh mặt 48x48 PNG (bộ 10k mặt, giữ để đối chiếu).
- `data/processed/audio_wav_10k/` — 79.907 file WAV 16 kHz mono 4 giây (bộ 10k tiếng, backend chính).
- `data/splits/` — manifest CSV cho 4 bộ: `face_10k_*`, `face_hq_*`, `audio_wav_10k_*`, `audio_wav_hq_*`.
- `data/raw/` — nguồn gốc: `crema/` (7.442 WAV), `asvp/` (13.964 WAV), `affectnet_face/` (2.000 ảnh contempt), `face_extra/` (3.500 ảnh).
- `data/MEAD/MEAD_v23/` — feature EmoFI-TTS (mel, pitch, energy, duration, face/spk embedding) + manifest train/val/test.
- `data/MEAD_corpus/MEAD_processed/` — WAV MEAD 22,05 kHz (18.458), PNG 1920x1080 (7.360), transcript.
- `data/MEAD_processed/gt_test_wavs_v23/` — 2.650 WAV test gốc.
- `data/.cache/kagglehub/datasets/msambare/fer2013/` — 35.887 ảnh FER2013 (nguồn FER duy nhất, `data/raw/fer2013.csv` không tồn tại).
- Đã xoá: 3 file zip MEAD trùng lặp (22,4 GB), 14.994 file `.pt` spectrogram không dùng (11,5 GB), bộ mel `.npy` cũ (6,57 GB) và các manifest mel cũ.
- Kiểm tra lại bằng `python scripts/verify_final.py` và `python scripts/du_data.py`.

- `data/raw/` (gitignore): đặt `fer2013.csv` và thư mục `audio/*.wav` tại đây, không sửa trực tiếp.
- `data/raw/crema/AudioWAV/` (gitignore, khuyến nghị): thêm 7.442 file WAV CREMA-D (91 speaker) để tăng đa dạng giọng nói. Tải bằng `python -m src.data.download_cremad` hoặc thủ công từ [Kaggle ejlok1/cremad](https://www.kaggle.com/datasets/ejlok1/cremad).
- `data/raw/asvp/{Audio,Bonus}/actor_X/*.wav` (gitignore, khuyến nghị): thêm ASVP-ESD bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` (13.964 WAV Audio + Bonus, giữ 12.227 file thuộc 9/13 nhãn) để bù surprise (5) từ 192 lên 1.778 và thêm 3 cảm xúc mới: contempt (7), boredom (8), excited (9). Tải bằng `kagglehub.dataset_download(...)` rồi chép vào `data/raw/asvp/` (xem `src/data/download_asvp.py`).
- `data/raw/affectnet_face/contempt/` (gitignore): ảnh khuôn mặt lớp contempt (7) cho nhánh mặt, crop sẵn 96x96.
- `data/raw/face_extra/boredom/` (gitignore): ảnh lớp boredom (8) từ Student Engagement, ảnh rộng → cần center-crop vuông.
- `data/raw/face_extra/excited/` (gitignore): ảnh lớp excited (9) — **hiện là proxy từ AffectNet `happy`**, chưa phải ground truth excited.
- `data/processed/face/` + `data/processed/audio/` (gitignore): output đã xử lý 48x48 và mel 128x128.
- `data/splits/` (gitignore): file `*_train/val/test.csv`, seed 42, audio split theo speaker. Cột audio: `filepath,speaker,label,source` (`source` là `ravdess`, `crema` hoặc `asvp`). Cột face: `label,pixels,Usage` (`Usage` là `Training`/`PublicTest`/`PrivateTest` cho FER2013 gốc, `extra` cho ảnh bổ sung).
- **Cả 2 nhánh dùng thang 10 lớp**: mặt 39.791 mẫu (train 31.441 / val 4.175 / test 4.175) gồm 35.887 FER2013 + 3.904 ảnh extra; tiếng 21.109 mẫu (train 14.457 / val 3.200 / test 3.452). Nhãn 0–9: `0 angry`, `1 disgust`, `2 fear`, `3 happy`, `4 sad`, `5 surprise`, `6 neutral`, `7 contempt`, `8 boredom`, `9 excited`.
- `data/processed/demo/` (được commit): 3–5 ảnh PNG + WAV mẫu nhẹ dưới 5 MB để demo 1 lệnh.

## Bộ HQ chất lượng nhất (KHUYẾN NGHỊ dùng cho train/eval chính)
- Sinh bằng `python -m src.data.make_hq_splits` từ bộ 10k, không build lại ảnh/mel.
- Train giữ 10k/lớp (mặt 70.000 gồm 33.864 real + 36.136 aug; tiếng 70.000 gồm 28.207 real + 41.793 aug) để đủ số lượng.
- Val/test CHỈ GIỮ BẢN REAL (bỏ hết `+aug`): mặt val/test mỗi bên 7.257 real (0 aug); tiếng val 4.946 real, test 4.961 real (0 aug).
- Val/test đã **cân bằng lại phân bố lớp** (`python -m src.data.rebalance_eval_splits`): mặt tổng lệch lớp = **2 mẫu** (đạt mức tối thiểu lý thuyết, chỉ `sad`/`surprise` lệch 1 vì tổng số mẫu lẻ); tiếng tổng lệch lớp = **21 mẫu** (tối ưu bằng MILP/HiGHS, đã chứng minh là nghiệm tối ưu). Chi tiết ở `docs/eda.md` mục 5.
- **Giới hạn lý thuyết của nhánh tiếng = 17 mẫu**, không thể về 0: lớp `disgust` chỉ có 25 speaker × 14 mẫu nên không chia đôi được. MILP đạt 21 (chênh 4 mẫu do tương tác đồng thời giữa các lớp). simulated annealing cũ chỉ đạt 73 mẫu — đã thay bằng MILP.
- Chống leakage: tiếng tách theo speaker (train 191 / val 39 / test 38, giao nhau = 0); mặt chia source thật stratify seed 42 trước rồi mới augment riêng từng split.
- Cột `quality` trong `*_hq_*.csv`: `real` / `aug` (+ `|proxy:...` cho 3 lớp mặt contempt/boredom/excited vốn là proxy từ disgust/neutral/happy — khi cần số sạch tuyệt đối hãy eval riêng 7 lớp gốc).
- Train đã cân bằng 10k/lớp nên class weight = 1.0 cả 10 lớp; eval dùng F1-macro trên val/test real-only (val/test lệch lớp thật: ví dụ mặt disgust chỉ 82 mẫu, tiếng excited val 76 / test 50).
- Đường dẫn trong `configs/data_config.yaml` (`hq_splits`): `data/splits/face_hq_{train,val,test}.csv` và `data/splits/audio_wav_hq_{train,val,test}.csv`. Lệnh train: `python -m src.training --branch face --train-csv data/splits/face_hq_train.csv --val-csv data/splits/face_hq_val.csv` (audio dùng bộ WAV, xem mục sau). Train dùng augment online (`src/data/transforms.py` cho mặt, `src/data/audio_transforms.py` SpecAugment cho tiếng), val/test không augment. Số worker đọc từ config (`num_workers: 4`), dùng `num_workers > 0` cần transform dạng class để pickle được trên Windows.

## Bộ WAV chuẩn 16 kHz mono 4 giây (MỚI, dùng trực tiếp waveform)
- Sinh bằng `python -m src.data.build_audio_wav_10k --target-per-class 10000` (script `src/data/build_audio_wav_10k.py`), chuẩn hóa mọi WAV về 16 kHz mono 4,0 giây PCM16.
- `data/processed/audio_wav_10k/{train,val,test}/*.wav` + `data/splits/audio_wav_10k_{train,val,test}.csv` và `data/splits/audio_wav_hq_{train,val,test}.csv` (cột `filepath,label,speaker,source,quality`).
- Train 70.000 WAV đủ 7.000/lớp (28.207 real + 41.793 aug bằng gain/time-shift/nhiễu/polarity trên waveform); val 4.961 WAV real-only (0 aug), test 4.946 WAV real-only (0 aug) — giữ nguyên split theo speaker (train 191 / val 42 / test 35, giao nhau = 0).
- Lệnh train: `python -m src.training --branch audio --train-csv data/splits/audio_wav_hq_train.csv --val-csv data/splits/audio_wav_hq_val.csv` (AudioDataset tự trích mel 128x128 từ WAV, có SpecAugment online cho train).
- Đường dẫn trong `configs/data_config.yaml` (`wav10k_dir`, `wav10k_splits`, `wav_hq_splits`).

## Bộ 10k gốc (giữ lại để đối chiếu, KHÔNG dùng eval chính vì val/test lẫn augment)
- Nhánh mặt `data/processed/face_10k/{train,val,test}/*.png` (100.000 ảnh 48x48) + `data/splits/face_10k_{train,val,test}.csv`: mỗi split đủ 7.000/1.500/1.500 mẫu cho cả 10 lớp. Nguồn thật gồm FER2013 thư mục ảnh (35.887) + ảnh extra `contempt/boredom/excited` (2.000/1.500/2.000) + PNG MEAD (7.360), chia 70/15/15 stratify seed 42 rồi augment offline riêng từng split (giữ ảnh gốc, chỉ augment phần thiếu).
- Nhánh tiếng: bộ mel `.npy` cũ đã bị xóa (6,57 GB) vì bộ WAV thay thế hoàn toàn. Muốn dựng lại mel từ WAV: `python -m src.data.build_audio_10k --target-per-class 10000`.
