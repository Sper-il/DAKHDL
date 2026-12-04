# Dữ liệu Emotion Fusion

> Thang cảm xúc chuẩn: **7 lớp** (angry, disgust, fear, happy, sad, surprise, neutral).

- `data/raw/` (gitignore): đặt `fer2013.csv` và thư mục `audio/*.wav` tại đây, không sửa trực tiếp.
- `data/raw/crema/AudioWAV/` (gitignore, khuyến nghị): thêm 7.442 file WAV CREMA-D (91 speaker) để tăng đa dạng giọng nói. Tải bằng `python -m src.data.download_cremad` hoặc thủ công từ [Kaggle ejlok1/cremad](https://www.kaggle.com/datasets/ejlok1/cremad).
- `data/raw/asvp/{Audio,Bonus}/actor_X/*.wav` (gitignore, khuyến nghị): thêm ASVP-ESD bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` (13.964 WAV Audio + Bonus, giữ 12.227 file thuộc 6/13 mã khớp thang 7 lớp) để bù `surprise` (5) từ 192 lên 1.778 mẫu. Tải bằng `kagglehub.dataset_download(...)` rồi chép vào `data/raw/asvp/` (xem `src/data/download_asvp.py`).
- `data/processed/face/` + `data/processed/audio/` (gitignore): output đã xử lý 48x48 và mel 128x128.
- `data/splits/` (gitignore): file `*_train/val/test.csv`, seed 42, audio split theo speaker. Cột audio: `filepath,speaker,label,source` (`source` là `ravdess`, `crema` hoặc `asvp`). Cột face: `label,pixels,Usage` (`Usage` là `Training`/`PublicTest`/`PrivateTest` cho FER2013 gốc).
- **Cả 2 nhánh dùng thang 7 lớp**: mặt 35.887 mẫu (train 28.709 / val 3.589 / test 3.589); tiếng 21.109 mẫu (train 14.457 / val 3.200 / test 3.452). Nhãn 0–6: `0 angry`, `1 disgust`, `2 fear`, `3 happy`, `4 sad`, `5 surprise`, `6 neutral`.
- `data/processed/demo/` (được commit): 3–5 ảnh PNG + WAV mẫu nhẹ dưới 5 MB để demo 1 lệnh.

> Ảnh bổ sung cho 3 lớp mở rộng (`affectnet_face/`, `face_extra/`) đã được loại khỏi thiết kế — xem `docs/decisions.md` (D-13, 2026-12-04).
