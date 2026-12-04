# Kiến trúc hệ thống Emotion Fusion (late fusion)

## Tổng quan
Hai nhánh độc lập cùng thang **7 lớp**, gặp nhau khi fusion. **Mỗi nhánh đúng 1 model** — không có model phụ thứ 3:

```
[Ảnh mặt 48x48 xám → nội suy 96x96] → Face-CNN (ResNet-18 grayscale 1 kênh, 11,17M) → probs_face[7]
[WAV 16kHz mono 4s] → Mel 128x128 → Audio-CNN (VGG-style 4 khối + GAP, 1,21M) → probs_audio[7]
probs_face[7] + probs_audio[7] → _align_probs (căn về min số lớp, chuẩn hoá lại) → Late Fusion (w_face * p_face + w_audio * p_audio, method=geometric) → emotion + confidence
```

Mã nguồn: `src/models/architectures.py` (`FaceCNN`, `AudioCNN`), `src/models/fusion.py` (`fuse_probs`), `src/models/architecture.py` (`build_model`).

## Module và trách nhiệm
- `src/data`: `face_dataset.py` (48x48, normalize mean 0,4597 std 0,2667 — lấy từ checkpoint, nhãn 0–6), `audio_dataset.py` (mel 128x128, SpecAugment chỉ train, chuẩn hóa toàn cục mean -58,3231 std 21,0296, nhãn 0–6), `split.py` (70/15/15, seed 42, tiếng split theo speaker), `make_splits.py` (map RAVDESS 8 mã + CREMA-D 6 mã + ASVP-ESD 6/13 mã), `make_processed.py` (PNG + mel `.npy` + `audio_*_proc.csv`), `labels.py` (thứ tự nhãn 7 lớp dùng chung).
- `src/models`: `architectures.py` (`FaceCNN` ResNet-18 1 kênh, `AudioCNN` VGG-style 4 khối), `architecture.py` (`build_model`, `build_loss`), `fusion.py` (`fuse_probs` gộp 7 lớp, hỗ trợ NumPy + Torch).
- `src/training`: `trainer.py` (train riêng từng nhánh, lưu best theo F1 val, early stopping), `trainer_legacy.py` (bộ đã train thật: `train.log`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`).
- `src/evaluation`: `metrics.py` (accuracy, F1 macro, confusion matrix 7×7), `data.py` (nạp test split + ghép cặp fusion), `__main__.py` (CLI đánh giá), `visualize.py` + `visualize_html.py` (sinh PNG + `report.html` offline — ✅ đã triển khai).
- `src/demo`: `__main__.py` (1 lệnh chạy ảnh + wav mẫu, đo latency, tự suy `num_classes` từ checkpoint) — ✅ đã triển khai; `emotion_predictor.py` + `realtime_app.py` (app realtime camera + micro).
- `web`: React 18 + Vite 6 + ONNX Runtime Web + MediaPipe — client realtime chạy 100% trong trình duyệt, xuất từ **đúng 2 model** (FaceCNN + AudioCNN).

## Số liệu đã chốt (kiểm chứng từ `results/runs/*/data_summary.json`, thang 7 lớp)
- **Mặt**: bộ cân bằng 10k — train 49.000 (7.000/lớp) / val 10.500 (1.500/lớp) / test 10.500 (1.500/lớp), ảnh xám 48×48, chuẩn hóa mean 0,4597 std 0,2667. (FER2013 gốc 35.887 mẫu là nguồn EDA — xem `docs/eda.md`.)
- **Tiếng**: 21.109 WAV, 246 speaker (RAVDESS 1.440 + CREMA-D 7.442 + ASVP-ESD 12.227), split train 14.457 (172 speaker) / val 3.200 (36) / test 3.452 (38), không leakage. Chuẩn hóa mean -58,3231 std 21,0296. Đủ 21.109 mel `.npy` trong `data/processed/audio/`.
- **Nhãn 0–6** (cả 2 nhánh cùng thứ tự): angry, disgust, fear, happy, sad, surprise, neutral.
- **Tham số model**: FaceCNN 11.173.831 · AudioCNN 1.206.439.

> Số liệu chi tiết theo nguồn (ASVP / CREMA-D / RAVDESS) nằm trong `results/runs/*/results.json`.

## Lý do late fusion có căn lớp
- Hai modalities khác tốc độ học, train riêng ổn định hơn early fusion.
- Cả 2 nhánh đều 7 lớp cùng thứ tự label → `_align_probs` căn theo `min` nên giữ nguyên 7 lớp, không mất thông tin lớp nào. Vẫn giữ fallback cắt về số lớp nhỏ hơn cho checkpoint cũ.
- Dễ ablation: so sánh mặt đơn, tiếng đơn và fusion trên cùng 7 lớp và cùng metric.
- Dễ mở rộng: thêm nhánh mới chỉ cần thêm trọng số, không sửa backbone.
