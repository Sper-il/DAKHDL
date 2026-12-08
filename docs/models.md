# Model Card — Emotion Fusion (Face-CNN + Audio-CNN + Late Fusion)

> Tài liệu kiến trúc model duy nhất. Đồng bộ với `configs/model_config.yaml` và `src/models/`.

## 1. Tổng quan
Hệ thống dùng **đúng 2 model** — mỗi nhánh **một** kiến trúc, không có nhánh phụ, không có multi-head:

```
[Ảnh xám 48x48 → nội suy 96x96] → Face-CNN (ResNet-18 grayscale, 11,17M tham số) → probs_face[7]
[WAV 16 kHz mono 4s] → Mel 128x128 → Audio-CNN (VGG-style 4 khối conv + GAP, 1,21M tham số) → probs_audio[7]
probs_face + probs_audio → Late Fusion (w_face * p_face + w_audio * p_audio) → emotion + confidence
```

| Nhánh | Model | Kiến trúc | Input | Tham số | Thang lớp |
|---|---|---|---|---|---|
| Mặt | `FaceCNN` | ResNet-18 1 kênh (backbone `self.backbone`) | ảnh xám 48×48 → nội suy 96×96 | 11,17M | 7 |
| Tiếng | `AudioCNN` | VGG-style 4 khối Conv-BN-ReLU×2 + MaxPool + GAP (`self.features` + `self.head`) | log-mel 128×128 | 1,21M | 7 |

> ✅ **Cố định 2 model.** Không có `part_head` (nhánh giải phẫu 3 vùng), không có `tone_head` (nhánh dải tần), không có model phụ thứ 3 — đã kiểm chứng trực tiếp từ `state_dict` của `best.pt` (`part_head.*` và `tone_head.*` đều vắng mặt).

Mã nguồn: `src/models/architectures.py` (định nghĩa `FaceCNN` + `AudioCNN`), `src/models/fusion.py` (`fuse_probs`), dựng chung qua `src/models/architecture.py::build_model(kind)`.

## 1b. Các biến thể model (hyperparameter tuning) — CODE ĐÃ CÓ, CHƯA CHẠY TRAIN THẬT

> **Cập nhật 2026-12-07:** đã **xoá 5 file model phụ** → chỉ còn **2 model duy nhất** (`resnet18_gray` mặt, `cnn_mel_4blocks` tiếng). Không gian tìm kiếm chỉ có 1 variant mỗi nhánh; tuning siêu tham số **không** đổi kiến trúc.
>
> **Cập nhật 2026-12-04 (sau khi gộp `origin/main` — `docs/decisions.md` D-21):** code khối T **đã có**:
> - `src/models/architecture.py::build_model(kind, variant=..., ...)` — hỗ trợ tham số `variant` + `build_face_model` / `build_audio_model` / `count_parameters` + hằng `FACE_VARIANTS` / `AUDIO_VARIANTS`.
> - `configs/tuning_space.yaml` — 1 variant mỗi nhánh × 5 siêu tham số × 5 giá trị.
> - `src/training/tuner.py`, `src/training/variant_search.py`, `src/training/baseline.py`, `src/training/colab_perf.py`.
>
> ⚠️ **Còn lại:** `src/training/__main__.py` **chưa có** subcommand `tune` (dùng `python -m src.training.tuner`); và **chưa chạy train thật** — cần máy có GPU + dữ liệu đầy đủ (`data/` bị `.gitignore`, đang ở máy khác).
>
> Kế hoạch: mỗi nhánh thử **1 kiến trúc** × **5 siêu tham số** (mỗi siêu tham số 5 giá trị = 5⁵ = 3125 tổ hợp), random search N trial, chọn theo `val_f1_macro`. Chi tiết ở `docs/plan_remaining.md` khối T và `docs/training.md` mục 5.
>
> **Quy tắc:** chỉ chọn siêu tham số trên **val**. Test set giữ kín tới bước eval cuối.
>
> 🎯 **Ưu tiên cao nhất cho nhánh tiếng** (theo chẩn đoán `docs/evaluation.md` mục 7d): nút thắt không phải capacity mà là **domain shift giữa 3 corpus** (ASVP 70,6 % / CREMA-D 59,3 % / RAVDESS 57,5 %). Vì vậy thứ tự nên làm là: **(1)** augmentation mô phỏng điều kiện ghi âm (gain, nhiễu nền, pitch/speed perturbation) → **(2)** train lâu hơn + LR cao hơn (checkpoint hiện tại đã hạ LR về ~1e-5 ở epoch 56/60) → **(3)** tăng `label_smoothing` (0,1 → 0,15–0,2) để giảm over-confidence → **(4)** mới đến đổi kiến trúc.

**Model hiện tại đang dùng (baseline đã train):**

| Nhánh | Variant | Kiến trúc | Ghi chú |
|-------|---------|-----------|---------|
| Mặt | `resnet18_gray` | ResNet-18 1 kênh, pretrained, `input_size=96` | Baseline — run `20261202-055803` |
| Tiếng | `cnn_mel_4blocks` | 4 khối conv + GAP + MLP, `dropout=0.45` | Baseline — run `20261117-063812` |

**Các variant có thể dùng khi tuning** (xem `FACE_VARIANTS` / `AUDIO_VARIANTS` trong `src/models/architecture.py`):

| Nhánh | Variant | Kiến trúc |
|-------|---------|-----------|
| Mặt | `resnet18_gray` | ResNet-18 1 kênh — variant duy nhất |
| Tiếng | `cnn_mel_4blocks` | VGG-style 4 khối — variant duy nhất |

> **2026-12-07**: đã **xoá 5 file model phụ** (`face_cnn.py` ResNet-50, `face_efficientnet.py`, `face_vit.py`, `audio_lstm.py`, `audio_wav2vec.py`) và gỡ tương ứng khỏi danh sách variant + `configs/tuning_space.yaml`. Hệ thống chỉ còn **2 model duy nhất** đúng thiết kế cuối cùng: `FaceCNN` (ResNet-18 1 kênh) + `AudioCNN` (VGG-style 4 khối) + late fusion. Tuning siêu tham số chạy trên chính 2 model này.

**5 siêu tham số** dùng khi tuning: `learning_rate`, `weight_decay`, `batch_size`, `dropout`, `label_smoothing` (thêm `class_weight_power` cho mặt / `spec_augment_prob` cho tiếng).

## 2. Danh mục cảm xúc
Thứ tự cố định dùng chung cho **cả 2 nhánh**, 7 lớp:

| ID | Nhãn | Ghi chú |
|----|------|---------|
| 0 | angry | Giận dữ |
| 1 | disgust | Ghê tởm |
| 2 | fear | Sợ hãi |
| 3 | happy | Vui vẻ |
| 4 | sad | Buồn |
| 5 | surprise | Ngạc nhiên (CREMA-D không có, bù từ ASVP-ESD) |
| 6 | neutral | Trung tính (gộp calm) |

Hằng số `DANH_SACH_CAM_XUC_EN` / `DANH_SACH_CAM_XUC_VI` trong `src/data/labels.py`. Cả `src/data/face_dataset.py` và `src/data/audio_dataset.py` dùng cùng thứ tự.

> 3 lớp mở rộng (contempt, boredom, excited) đã bị loại khỏi thiết kế — xem `docs/decisions.md` (2026-12-04).

## 3. Face-CNN — nhánh khuôn mặt (7 lớp)
- **Backbone**: ResNet-18, `pretrained=True` theo `configs/model_config.yaml`.
- **Thích ứng ảnh xám**: `conv1` từ 3 kênh về 1 kênh, khởi tạo bằng trung bình trọng số RGB (`old.weight.mean(dim=1)`), giữ lại khả năng transfer learning. Xem `src/models/architectures.py`.
- **Head**: `fc` thay bằng `Linear(in_features, 7)` (có `Dropout(0.35)` vì checkpoint dùng dropout > 0).
- **Input**: batch `[B,1,48,48]` → `forward` nội suy bilinear lên **96×96** (`input_size=96` theo checkpoint) → normalize mean 0,4597 std 0,2667 (lấy từ checkpoint, không hardcode 0,5).
- **Output**: logits `[B,7]`, softmax thành `probs[7]`.
- **Tham số**: 11.173.831 (khớp `web/public/models/runs_metadata.json` → `params: 11173831`).
- **Loss**: `CrossEntropyLoss` có trọng số lớp khi mất cân bằng, dựng qua `build_loss(class_weights)`. (Bộ train của checkpoint hiện tại đã cân bằng 7.000/lớp nên trọng số gần như đều — xem `docs/data.md` mục 2.)
- **Không có** nhánh phụ `part_head` (3 vùng giải phẫu) — đã loại khỏi thiết kế cuối cùng.

## 4. Audio-CNN — nhánh giọng nói (7 lớp)
- **Kiến trúc (VGG-style)**: 4 khối `Conv2d-BatchNorm-ReLU x2 + MaxPool2d(2)`, kênh tăng dần 32 → 64 → 128 → 256, sau đó `AdaptiveAvgPool2d(1)`. Xem `src/models/architectures.py`.
- **Head**: `Flatten → Dropout(0,45) → Linear(256,128) → ReLU → Dropout(0,45) → Linear(128,7)`.
- **Input**: Mel-spectrogram log-mel `[B,1,128,128]` (128 mel × 128 khung), chuẩn hóa theo mean `-58,3231` / std `21,0296` (lấy từ checkpoint, **không** dùng 0,5).
- **Output**: logits `[B,7]`, softmax thành `probs[7]`.
- **Tham số**: 1.206.439 (khớp `runs_metadata.json` → `params: 1206439`), nhẹ hơn nhánh mặt nhiều, train nhanh trên CPU.
- **Nguồn nhãn**: RAVDESS (7 lớp) + CREMA-D (6 lớp, thiếu surprise) + ASVP-ESD (bù surprise). Xem `ASVP_MAP` trong `src/data/make_splits.py`.
- **Không có** nhánh phụ `tone_head` (dải tần / ngữ điệu) — đã loại khỏi thiết kế cuối cùng.

## 5. Late Fusion
- **Công thức**: `p_fused = w_face * p_face + w_audio * p_audio`, sau đó chuẩn hóa tổng bằng 1. Mặc định `w_face=0,5`, `w_audio=0,5`.
- **Căn lớp**: cả 2 nhánh đều `[7]` cùng thứ tự label → `_align_probs` căn theo `min` nên giữ nguyên 7 lớp. Vẫn hỗ trợ fallback cắt về số lớp nhỏ hơn nếu 1 nhánh dùng checkpoint cũ.
- **Hàm**: `fuse_probs(p_face, p_audio, w_face, w_audio)` trong `src/models/fusion.py`. Hỗ trợ cả **NumPy** (vòng eval) lẫn **PyTorch** (forward trong lúc train) qua cơ chế tự phát hiện kiểu tensor.
- **Tune trọng số**: `tune_on_val: true` trong `model_config.yaml`, học trên tập val ở giai đoạn eval, không tune trong lúc train nhánh.
- **Vì sao late fusion**: 2 modalities khác tốc độ học, train riêng ổn định hơn early fusion; dễ ablation mặt đơn / tiếng đơn / fusion; thêm nhánh mới chỉ cần thêm trọng số.

## 6. Config kiến trúc
File `configs/model_config.yaml`:

```yaml
face:
  name: face_resnet18_gray
  in_channels: 1
  num_classes: 7
  pretrained: true
  input_size: 96             # khớp checkpoint 20261202-055803
  dropout: 0.35              # khớp checkpoint 20261202-055803
audio:
  name: audio_cnn_4blocks
  in_channels: 1
  num_classes: 7
  dropout: 0.45              # khớp checkpoint 20261117-063812
fusion:
  method: geometric          # arithmetic | geometric
  w_face: 0.5
  w_audio: 0.5
  tune_on_val: true
```

Số lớp nằm trong config, không hardcode trong code. `build_model(kind)` đọc từ config; `demo/` và `evaluation/` tự suy `num_classes` từ shape checkpoint để tương thích checkpoint cũ.

> ✅ **Giá trị trong `model_config.yaml` đã đồng bộ với checkpoint** (sửa 2026-12-04, D-17): `face.input_size=96`, `face.dropout=0.35`, `audio.dropout=0.45`. Verify: `load_state_dict(ckpt["model"], strict=False)` → **missing=0, unexpected=0** cho cả 2 nhánh.
>
> ⚠️ Trước đây config để mặc định `input_size=48`, `dropout=0.3` → train lại sẽ ra kiến trúc **khác checkpoint** (và `src/training/__main__.py` còn không truyền `input_size` cho `build_model` → face luôn ở 48×48). Cả hai đã sửa.

## 7. Kiểm tra nhanh
```bash
pytest tests/unit -q
python -m src.models  # forward 1 batch giả, in shape + số tham số
```

Forward 1 batch phải đúng shape mặt `[B,7]`, tiếng `[B,7]`, fusion ra `[B,7]` chuẩn hóa tổng bằng 1. Test suite gồm các case: fusion 7 lớp, fusion fallback số lớp nhỏ hơn, fusion NumPy↔Torch parity, forward `FaceCNN`/`AudioCNN` ở 7 và 10 lớp, shape SpecAugment, label range.

## 8. Giới hạn và hướng nâng cấp
- Chỉ ảnh xám 48x48, chưa chịu mặt nghiêng mạnh hay che khuất.
- Chỉ WAV 16 kHz mono 3–5 giây, chưa chịu nhiễu nền lớn.
- Lớp `surprise` ở nhánh tiếng chỉ có ở ASVP-ESD → model có thể học "bộ nào thu âm"; đã tách kết quả theo nguồn để đối chiếu.
- Fusion tuyến tính đơn giản, chưa học attention theo mẫu.
- Hướng nâng cấp: SpecAugment mạnh hơn, học trọng số fusion trên val, thử backbone nhẹ (MobileNet) để chạy edge.
