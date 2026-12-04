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

## 1b. Các biến thể model (hyperparameter tuning) — CHƯA TRIỂN KHAI

> **Trạng thái: chưa làm.** Bước 1.3–1.6 của `docs/plan_remaining.md` chưa thực hiện — hiện chưa có `configs/tuning_space.yaml` và `src/training/tuner.py` trong repo.
>
> Kế hoạch dự kiến: mỗi nhánh thử **4 kiến trúc** × **6 siêu tham số** (mỗi siêu tham số 6–7 giá trị), random search 40 trial/variant = **160 trial mỗi nhánh**. Chi tiết ở `docs/plan_remaining.md` khối T (T0–T6) và `docs/training.md` mục 5.
>
> **Quy tắc:** chỉ chọn siêu tham số trên **val**. Test set giữ kín tới bước eval cuối.

**Model hiện tại đang dùng (baseline đã train):**

| Nhánh | Variant | Kiến trúc | Ghi chú |
|-------|---------|-----------|---------|
| Mặt | `resnet18_gray` | ResNet-18 1 kênh, pretrained, `input_size=96` | Baseline — run `20261202-055803` |
| Tiếng | `cnn_4blocks` | 4 khối conv + GAP + MLP, `dropout=0.45` | Baseline — run `20261117-063812` |

**6 siêu tham số** dự kiến dùng khi tuning: `learning_rate`, `weight_decay`, `batch_size`, `dropout`, `label_smoothing`, và `class_weight_power` (mặt) / `spec_augment_prob` (tiếng).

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
audio:
  name: audio_cnn_4blocks
  in_channels: 1
  num_classes: 7
  dropout: 0.3
fusion:
  method: weighted_average
  w_face: 0.5
  w_audio: 0.5
  tune_on_val: true
```

Số lớp nằm trong config, không hardcode trong code. `build_model(kind)` đọc từ config; `demo/` và `evaluation/` tự suy `num_classes` từ shape checkpoint để tương thích checkpoint cũ.

> **Lưu ý:** giá trị checkpoint đã train khác giá trị mặc định trong config — checkpoint mặt dùng `input_size=96`, `dropout=0.35`; checkpoint tiếng dùng `dropout=0.45`. `src/evaluation/data.py::build_branch_model()` đọc đúng giá trị từ `ckpt["cfg"]["model"]` nên không bị lệch.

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
