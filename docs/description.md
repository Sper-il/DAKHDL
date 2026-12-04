# Mô tả project Emotion-Fusion

> **Thang cảm xúc chuẩn: 7 lớp cơ bản.** Ba lớp mở rộng (contempt, boredom, excited) đã được loại bỏ khỏi thiết kế vì thiếu dữ liệu đủ tin cậy (ảnh `excited` chỉ là proxy từ `happy`). Thang 7 lớp khớp với checkpoint đã train.

## 1. Tên + tagline
- **Tên đầy đủ**: Nghiên cứu và xây dựng hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning
- **Slug**: `emotion-fusion`
- **Tagline**: Nhận diện 7 cảm xúc cơ bản từ ảnh khuôn mặt và giọng nói bằng Deep Learning với fusion muộn; cả 2 nhánh dùng chung thang 7 lớp, báo cáo bằng một file HTML offline.

## 2. Problem — Bài toán là gì, vì sao quan trọng?
- **Bài toán**: Phân loại (classification) cảm xúc từ 2 modalities. Cả 2 nhánh dùng thang **7 lớp**: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6). Nhánh mặt: ResNet-18 trên ảnh xám 48×48. Nhánh tiếng: CNN 4 khối trên phổ Mel 128×128. Fusion gộp trực tiếp 7 lớp.
- **Vì sao quan trọng**: Cảm xúc là tín hiệu cốt lõi trong tương tác người–máy. Hệ thống hỗ trợ giáo dục (đánh giá hứng thú học tập), tư vấn tâm lý sơ bộ và chăm sóc khách hàng. Kết hợp mặt + tiếng giúp ổn định hơn chỉ dùng một kênh, đúng yêu cầu đa mô hình của đề tài.
- **Ví dụ**: Cho ảnh mặt 48x48 đang cười + câu nói 4 giây vui vẻ → hệ thống trả về `happy` với confidence 0,87.

## 3. Target users — Ai dùng, ở đâu, kỳ vọng gì?
- **Người dùng chính**: Sinh viên thực hiện đồ án và giảng viên chấm bài; nhà nghiên cứu AI cần baseline đa mô hình gọn nhẹ.
- **Bối cảnh**: Chạy trên máy lab có GPU (fallback CPU-only), dữ liệu để sẵn trong `data/raw/`, xem kết quả qua `report.html` mở bằng double-click và `results/eda/report.html`, không cần mạng.
- **Kỳ vọng output**: Nhãn cảm xúc + phân bố xác suất (mặt 7 lớp, tiếng 7 lớp, fusion 7 lớp) + thời gian suy luận (ms). Kết quả trung thực, có cả case sai để phân tích.

## 4. Input / Output
- **Input nhánh mặt**: Ảnh xám 48×48, 1 kênh → nội suy 96×96. **Checkpoint hiện tại train trên bộ cân bằng 10k**: 49.000 train (7.000/lớp) / 10.500 val (1.500/lớp) / 10.500 test (1.500/lớp), 7 lớp cơ bản. (FER2013 gốc 35.887 mẫu vẫn là nguồn EDA — xem `docs/data.md` mục 2.) Ví dụ `data/processed/demo/face_01_label0.png`.
- **Input nhánh tiếng**: File WAV 16 kHz mono dài 3–5 giây, chuẩn hóa về 4 giây, chuyển thành Mel-spectrogram 128 mel × 128 khung. Nguồn gộp 3 bộ tổng 21.109 WAV, 246 speaker: RAVDESS 1.440 file (24 speaker) + CREMA-D 7.442 file (91 speaker) + ASVP-ESD bản Kaggle 12.227 file dùng được (131 speaker Audio + Bonus). Split theo speaker, seed 42: train 14.457 (172 speaker) / val 3.200 (36 speaker) / test 3.452 (38 speaker), giao nhau rỗng. Ví dụ `data/processed/demo/voice_01_label6.wav`.
- **Output**: JSON gồm `emotion`, `confidence`, `probs_face[7]`, `probs_audio[7]`, `probs_fused[7]`, `inference_time_ms`. Ví dụ:
```json
{
  "emotion": "happy",
  "confidence": 0.87,
  "probs_fused": [0.02, 0.01, 0.01, 0.87, 0.03, 0.05, 0.01],
  "inference_time_ms": 42
}
```
- **Splits**: 70/15/15, seed 42. Mặt giữ cột `Usage` gốc (stratify ngầm định), tiếng split theo speaker để chống leakage. File split nằm ở `data/splits/face_*.csv` và `data/splits/audio_*.csv` kèm `audio_*_proc.csv` trỏ tới mel `.npy` đã vật liệu hoá đủ 21.109 file.

## 5. Core features
| Độ ưu tiên | Tính năng | Lý do |
|------------|-----------|-------|
| Must | Data pipeline mặt (48×48, tập cân bằng 10k) + tiếng (mel 128×128, 21.109 mẫu), split đúng chuẩn | Không có dữ liệu sạch thì mọi model đều sai |
| Must | Face-CNN 7 lớp + Audio-CNN 7 lớp + late fusion 7 lớp | Yêu cầu cốt lõi của đề tài đa mô hình, đã khớp dữ liệu thực tế |
| Must | Eval 2 lớp + `report.html` offline | Chứng minh metric và cho giảng viên chấm không cần mạng |
| Must | Demo 1 lệnh `python -m src.demo` | Tiêu chí chạy được end-to-end |
| Should | Confusion matrix per-class (mặt 7×7, tiếng 7×7) + 5 case tệ nhất | Phân tích lỗi trung thực, tăng điểm báo cáo |
| Should | Thử realtime webcam/micro | Điểm cộng trình diễn nếu latency cho phép |
| Could | Export ONNX, Gradio UI, API FastAPI | Để tương lai, không làm trong MVP |

## 6. Out of scope (MVP không làm)
- Nhận diện nhiều người trong cùng một ảnh.
- Phân tích video dài hoặc hội thoại nhiều lượt.
- 3 lớp mở rộng (contempt, boredom, excited) — đã loại khỏi thiết kế vì dữ liệu không đủ tin cậy.
- 4 nhãn ASVP-ESD còn lại: pleasure (10), pain (11), disappointment (12), breath (13) — đã loại ở bước `make_splits`.
- Triển khai mobile hoặc edge thiết bị yếu.

## 7. Success criteria
- Accuracy mặt ≥ 0,65 trên test 7 lớp.
- Accuracy tiếng ≥ 0,60 trên test 7 lớp.
- Accuracy fusion ≥ 0,70 trên 7 lớp và cao hơn nhánh đơn tốt nhất ≥ 3 điểm, F1 macro ≥ 0,60.
- Latency end-to-end ≤ 200 ms/mẫu trên GPU lab.
- `report.html` dưới 10 MB, mở offline bằng double-click, số khớp `metrics.json`.
- Demo 1 lệnh chạy được trên máy sạch sau khi cài `requirements.txt`.
- Không leakage speaker: giao train/val/test rỗng (đã kiểm chứng).

## 8. Mô tả các module
### Module: data
- Làm gì: Load, augment và chia split cho 2 nhánh mặt và tiếng.
- Input: `fer2013.csv` + `audio/*.wav` + `crema/AudioWAV/*.wav` + `asvp/{Audio,Bonus}/actor_*/*.wav`.
- Output: `{'image': [1,48,48], 'label 0-6}` và `{'mel': [1,128,128], 'label 0-6}`.
- Tiêu chí thành công: 1 batch đúng shape, không leakage speaker, val/test không dính augment train, đủ 21.109 mel `.npy`.
- Ngoài phạm vi: Không train model trong module này.

### Module: models
- Làm gì: Face-CNN (ResNet-18 grayscale 1 kênh, 7 lớp) + Audio-CNN (VGG-style 4 khối conv + GAP, 7 lớp) + `fuse_probs` gộp 7 lớp. **Chỉ 2 model, không có nhánh phụ.**
- Input: Batch `[B,1,48,48]` (mặt, nội suy 96×96) hoặc `[B,1,128,128]` (tiếng).
- Output: `probs_face [B,7]`, `probs_audio [B,7]`, `probs_fused [B,7]` sau fusion.
- Tiêu chí thành công: Forward 1 batch không lỗi shape, tổng params vừa VRAM lab.
- Ngoài phạm vi: Không viết trainer trong module này.

### Module: training
- Làm gì: Train riêng từng nhánh, lưu best theo F1 val, hỗ trợ resume và early stopping.
- Input: Loader train/val + `configs/face.yaml` / `configs/audio.yaml` (CLI `train_cli`) hoặc `configs/train_config.yaml` (CLI `python -m src.training`).
- Output: Checkpoint best trong `results/runs/<ts>/` (CLI `train_cli`) hoặc `models/checkpoints/<branch>/` (CLI chuẩn skill) + log `results/runs/<ts>/`.
- Tiêu chí thành công: Overfit được 1 batch nhỏ, loss val giảm ổn định, có best checkpoint.
- Ngoài phạm vi: Không tune trọng số fusion ở đây (để cho eval).

### Module: evaluation + visualization
- Làm gì: Tính accuracy, F1 macro, confusion matrix (mặt 7×7, tiếng 7×7, fusion 7×7), latency rồi render `report.html` offline.
- Input: Checkpoint best + test split + `configs/eval_config.yaml`.
- Output: `metrics.json`, `plots/*.png`, `report.html` duy nhất.
- Tiêu chí thành công: Số trong HTML khớp JSON, đủ bảng pass/fail, đồ thị loss, mẫu tốt/xấu.
- Ngoài phạm vi: Không sửa model hay data trong module này.

### Module: demo
- Làm gì: Chạy 1 lệnh với ảnh + wav mẫu, đo latency live, sinh `index.html` rút gọn.
- Input: PNG + WAV trong `data/processed/demo/`.
- Output: JSON emotion + `results/demo/<ts>/index.html`.
- Tiêu chí thành công: Fresh clone + 1 lệnh là chạy được, output đúng format API đã chốt.
- Ngoài phạm vi: Không làm realtime webcam trong MVP (đã có ở `web/`).
