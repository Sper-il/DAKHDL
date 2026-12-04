# Kiến trúc hệ thống Emotion Fusion (late fusion)

## Tổng quan
Hai nhánh độc lập cùng thang **7 lớp**, gặp nhau khi fusion:

```
[Ảnh mặt 48x48 xám] → Face-CNN (ResNet-18 grayscale, 7 lớp) → probs_face[7]
[WAV 16kHz mono 4s] → Mel 128x128 → Audio-CNN (CNN 4 khối + GAP, 7 lớp) → probs_audio[7]
probs_face[7] + probs_audio[7] → _align_probs (căn về min số lớp, chuẩn hoá lại) → Late Fusion (w_face * p_face + w_audio * p_audio) → emotion + confidence
```

Mã nguồn: `src/models/architectures.py` (`FaceCNN`, `AudioCNN`), `src/models/fusion.py` (`fuse_probs`), `src/models/architecture.py` (`build_model`).

## Module và trách nhiệm
- `src/data`: `face_dataset.py` (48x48, normalize mean 0,5 std 0,5, nhãn 0–6), `audio_dataset.py` (mel 128x128, SpecAugment chỉ train, nhãn 0–6), `split.py` (70/15/15, seed 42, tiếng split theo speaker), `make_splits.py` (map RAVDESS 8 mã + CREMA-D 6 mã + ASVP-ESD 6/13 mã), `make_processed.py` (PNG + mel `.npy` + `audio_*_proc.csv`), `labels.py` (thứ tự nhãn 7 lớp dùng chung).
- `src/models`: `architectures.py` (`FaceCNN`, `AudioCNN`), `architecture.py` (`build_model`, `build_loss`), `fusion.py` (`fuse_probs` gộp 7 lớp, hỗ trợ NumPy + Torch).
- `src/training`: `trainer.py` (train riêng từng nhánh, lưu best theo F1 val, early stopping), `trainer_legacy.py` (bộ đã train thật: `train.log`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`).
- `src/evaluation`: `metrics.py` (accuracy, F1 macro, confusion matrix 7×7), `data.py` (nạp test split + ghép cặp fusion), `__main__.py` (CLI đánh giá), `visualize.py` + `visualize_html.py` (⏳ chưa triển khai).
- `src/demo`: `__main__.py` (1 lệnh chạy ảnh + wav mẫu, đo latency, tự suy `num_classes` từ checkpoint) — ⏳ chưa triển khai.
- `web`: React 18 + Vite 6 + ONNX Runtime Web + MediaPipe — client realtime chạy 100% trong trình duyệt.

## Số liệu đã chốt (kiểm chứng ngày 2026-11-15, thang 7 lớp)
- Mặt: FER2013 35.887 mẫu (train 28.709 / val 3.589 / test 3.589 theo cột `Usage` gốc). Split cuối giữ nguyên phân bố nhãn gốc của FER2013.
- Tiếng: 21.109 WAV, 246 speaker (RAVDESS 1.440 + CREMA-D 7.442 + ASVP-ESD 12.227), split train 14.457 (172 speaker) / val 3.200 (36) / test 3.452 (38), không leakage. Đủ 21.109 mel `.npy` trong `data/processed/audio/`.
- Nhãn 0–6 (cả 2 nhánh cùng thứ tự): angry, disgust, fear, happy, sad, surprise, neutral.
- Phân bố nhãn nhánh mặt (train / val / test): angry 3995/467/491, disgust 436/56/55, fear 4097/496/528, happy 7215/895/879, sad 4830/653/594, surprise 3171/415/416, neutral 4965/607/626.
- Phân bố nhãn nhánh tiếng (train / val / test): angry 1949/443/524, disgust 988/208/267, fear 1778/431/434, happy 2063/570/698, sad 3083/620/454, surprise 1177/298/303, neutral 2056/446/471.

> Số liệu chi tiết theo nguồn (ASVP / CREMA-D / RAVDESS) nằm trong `results/runs/*/results.json`.

## Lý do late fusion có căn lớp
- Hai modalities khác tốc độ học, train riêng ổn định hơn early fusion.
- Cả 2 nhánh đều 7 lớp cùng thứ tự label → `_align_probs` căn theo `min` nên giữ nguyên 7 lớp, không mất thông tin lớp nào. Vẫn giữ fallback cắt về số lớp nhỏ hơn cho checkpoint cũ.
- Dễ ablation: so sánh mặt đơn, tiếng đơn và fusion trên cùng 7 lớp và cùng metric.
- Dễ mở rộng: thêm nhánh mới chỉ cần thêm trọng số, không sửa backbone.
