# Model Card — Emotion Fusion (Face + Audio + Late Fusion)

> Tài liệu kiến trúc model duy nhất. Đồng bộ với `configs/model_config.yaml` và `src/models/`.

## 1. Tổng quan

Hệ thống gồm 2 nhánh độc lập cùng thang 10 lớp, sau đó gộp bằng late fusion có trọng số:

```
[Ảnh xám 48x48] ─→ Face branch (ResNet-50 | EfficientNet-B0/B2 | ViT) ─→ probs_face[10]
[WAV 16 kHz mono 4s] ─→ Audio branch (CNN+Mel | BiLSTM | Wav2Vec2) ───→ probs_audio[10]
probs_face + probs_audio ─→ Late Fusion (w_face·p_face + w_audio·p_audio) ─→ emotion + confidence
```

Mã nguồn: `src/models/face_cnn.py` (ResNet-50), `src/models/face_efficientnet.py` (B0/B2),
`src/models/face_vit.py` (ViT), `src/models/audio_cnn.py` (CNN+Mel), `src/models/audio_lstm.py` (BiLSTM),
`src/models/audio_wav2vec.py` (Wav2Vec2), `src/models/fusion.py`.
Dựng chung qua `src/models/architecture.py::build_model(branch, variant, ...)`.

## 1b. Danh mục model (hyperparameter tuning)

Mỗi nhánh có **nhiều kiến trúc** để đối chiếu. Không gian tìm kiếm khai báo tại `configs/tuning_space.yaml`.

### Nhánh mặt

| Variant | Kiến trúc | Input | Tham số | Ghi chú |
|---|---|---|---|---|
| `resnet50_gray` | ResNet-50, 1 kênh, ImageNet pretrained | `[B,1,48,48]` | ~23,5M | Baseline mặt |
| `resnet50_gray_nopretrain` | ResNet-50, không pretrained | `[B,1,48,48]` | ~23,5M | Kiểm chứng pretrained có thật sự giúp không |
| `efficientnet_b0_gray` | EfficientNet-B0, 1 kênh, pretrained | `[B,1,48,48]` | ~4,0M | Nhẹ, nhanh trên CPU |
| `efficientnet_b2_gray` | EfficientNet-B2, 1 kênh, pretrained | `[B,1,48,48]` | ~7,7M | Cân bằng capacity/tốc độ |
| `vit_small_gray` | ViT-S/16 patch 4 (HF), 1 kênh, pretrained | `[B,1,48,48]` | ~21,5M | Attention, cần nhiều epoch hơn |

### Nhánh tiếng

| Variant | Kiến trúc | Input | Tham số | Ghi chú |
|---|---|---|---|---|
| `cnn_mel_4blocks` | 4×(Conv-BN-ReLU×2+MaxPool) + GAP + MLP | `[B,1,128,128]` mel | ~1,2M | Baseline tiếng, nhẹ nhất |
| `bilstm_mel` | Mel → Conv stem → 2 tầng BiLSTM → head | `[B,1,128,128]` mel | ~3,5M | Nắm trục thời gian |
| `wav2vec2_base` | Wav2Vec2 pretrained (HF) + head tuyến tính | `[B,16000]` waveform | ~94M | Mạnh nhất, cần GPU |
| `wav2vec2_base_finetune` | Như trên nhưng đóng băng feature extractor | `[B,16000]` waveform | ~94M (trainable ~0,3M) | Hợp CPU hơn |

**6 siêu tham số** mỗi nhánh: `learning_rate`, `weight_decay`, `batch_size`, `dropout`, `label_smoothing`, và `class_weight_power` (mặt) / `spec_augment_prob` (tiếng).

> **Quy tắc:** chỉ chọn siêu tham số trên **val**. Test set giữ kín tới bước eval cuối.

## 2. Danh mục cảm xúc

Thứ tự cố định dùng chung cho **cả 2 nhánh**, 10 lớp:

| ID | Nhãn | Ghi chú |
|----|------|---------|
| 0 | angry | Giận dữ |
| 1 | disgust | Ghê tởm (lớp hiếm nhất FER2013) |
| 2 | fear | Sợ hãi |
| 3 | happy | Vui vẻ |
| 4 | sad | Buồn |
| 5 | surprise | Ngạc nhiên (CREMA-D không có, bù từ ASVP-ESD) |
| 6 | neutral | Trung tính (gộp calm) |
| 7 | contempt | Khinh bỉ — ảnh từ AffectNet, tiếng từ ASVP-ESD |
| 8 | boredom | Chán nản — ảnh từ Student Engagement, tiếng từ ASVP-ESD |
| 9 | excited | Hào hứng — ảnh là proxy từ AffectNet happy, tiếng từ ASVP-ESD |

Hằng số: `EMOTIONS` (10 lớp) và `EMOTIONS_7` (7 lớp gốc) trong `src/models/fusion.py`.
Cả `src/data/face_dataset.py` và `src/data/audio_dataset.py` dùng cùng thứ tự.

## 3. Nhánh mặt

### 3.1 ResNet-50 grayscale (`resnet50_gray`)

- **Backbone**: ResNet-50 (`torchvision.models`), `pretrained=True` theo config.
- **Thích ứng ảnh xám**: `conv1` từ 3 kênh về 1 kênh, khởi tạo bằng trung bình trọng số RGB
  (`old.weight.mean(dim=1, keepdim=True)`) → giữ khả năng transfer learning.
- **Head**: `fc` thay bằng `Linear(in_features, num_classes)`.
- **Input**: `[B,1,48,48]`, normalize mean 0,5 std 0,5.
- **Tham số**: ~23,5M.

### 3.2 EfficientNet-B0 / B2 grayscale (`efficientnet_b0_gray`, `efficientnet_b2_gray`)

- **Backbone**: `torchvision.models.efficientnet_b0` / `efficientnet_b2`.
- **Thích ứng ảnh xám**: `features[0][0]` (Conv2d 3→1 kênh) khởi tạo bằng trung bình RGB.
- **Head**: `classifier` (`Dropout` + `Linear`) thay bằng `Linear(num_classes)`.
- **Input**: `[B,1,48,48]`.
- **Tham số**: B0 ~4,0M · B2 ~7,7M.

### 3.3 Vision Transformer (`vit_small_gray`)

- **Backbone**: `transformers.ViTModel` (`google/vit-small-patch16-224`), `image_size=48`,
  `patch_size=4` → lưới 12×12 = 144 token + 1 token CLS.
- **Ảnh xám**: `num_channels=1` ngay từ config nên không cần sửa conv layer
  (`ignore_mismatched_sizes=True` cho phép nạp trọng số RGB vào conv 1 kênh).
- **Head**: token CLS `out[:,0,:]` (384 chiều) → `Dropout → Linear(384, num_classes)`.
- **Input**: `[B,1,48,48]`.
- **Tham số**: ~21,5M.
- **Vì sao dùng `transformers` chứ không `torchvision`**: torchvision chỉ có `vit_b_16`
  (86M tham số — quá nặng cho ảnh 48px). `google/vit-small-patch16-224` nhẹ hơn ~4×.
- **Lưu ý**: ViT pretrained trên ảnh màu 224px — ở 48px xám khó học hơn CNN, cần LR nhỏ hơn
  và nhiều epoch hơn. Khuyến nghị `learning_rate=1e-4`, `weight_decay=0.05`.

### 3.4 Loss chung

`CrossEntropyLoss` có trọng số lớp khi mất cân bằng (FER2013 disgust ít mẫu), dựng qua
`build_loss(class_weights)` trong `src/models/architecture.py`.

## 4. Nhánh tiếng

### 4.1 CNN + Mel Spectrogram (`cnn_mel_4blocks`)

- **Kiến trúc**: 4 khối `Conv2d-BatchNorm-ReLU×2 + MaxPool2d(2)`, kênh 32 → 64 → 128 → 256,
  sau đó `AdaptiveAvgPool2d(1)`.
- **Head**: `Flatten → Dropout(0,3) → Linear(256,128) → ReLU → Dropout(0,3) → Linear(128,10)`.
- **Input**: log-mel `[B,1,128,128]` (128 mel × 128 khung), chuẩn hóa mean/std theo mẫu.
- **Tham số**: ~1,2M — nhẹ nhất, train nhanh trên CPU.
- **Nguồn mel**: `AudioDataset._load_mel` trích từ WAV 16 kHz mono 4s bằng librosa
  (`melspectrogram` → `power_to_db`), hoặc đọc `.npy` nếu có.

### 4.2 BiLSTM trên Mel (`bilstm_mel`)

- **Kiến trúc**:
  1. **Conv stem**: 2 tầng `Conv2d(1→64, k=3) + BN + ReLU + MaxPool2d(2)` → `[B,64,64,64]`
     (giảm tần số khung, tăng số kênh).
  2. **Flatten theo tần số**: `[B,64,64,64]` → `[B,64,64,64]` giữ trục thời gian ở giữa,
     reshape thành chuỗi `[B, T', F']` với `F'=64` là feature mỗi bước thời gian.
  3. **BiLSTM**: 2 tầng, `hidden=128`, `bidirectional=True`, `batch_first=True`,
     `dropout=0.3` giữa các tầng.
  4. **Head**: lấy `output[:, -1, :]` (hidden state cuối) → `Dropout → Linear(256,10)`.
- **Input**: log-mel `[B,1,128,128]`.
- **Tham số**: ~2,7M.
- **Ưu điểm**: nắm được phụ thuộc dài hạn theo thời gian (nhịp nói, ngữ điệu).
- **Nhược điểm**: chậm hơn CNN ~3–5× trên CPU do recurrence tuần tự.

### 4.3 Wav2Vec 2.0 (`wav2vec2_base`, `wav2vec2_base_finetune`)

- **Backbone**: `transformers.Wav2Vec2Model` (`facebook/wav2vec2-base`, 95M tham số, pretrained).
- **Input**: waveform thô `[B, 16000]` (16 kHz mono, 1 giây) — **không** dùng mel.
- **Đầu vào mô hình**: `Wav2Vec2Model` với `config.do_stable_layer_norm=False`,
  `config.freeze_feature_encoder=True` (biến thể `finetune` để mở feature encoder).
- **Head**: `Dropout → Linear(768, num_classes)` lấy `last_hidden_state[:, 0, :]` (token đầu = CLS-like).
- **Tham số**: ~94M; biến thể `finetune` chỉ ~0,3M tham số được huấn luyện.
- **Yêu cầu cài đặt**: `pip install transformers` (đã có sẵn 5.23.0) — tải trọng số pretrained
  cần mạng (~360 MB), lần đầu sẽ cache vào `~/.cache/huggingface`.
- **Cảnh báo tài nguyên**: mô hình nặng, chạy trên CPU rất chậm. Khuyến nghị dùng
  `wav2vec2_base_finetune` (đóng băng encoder) khi chỉ có CPU.
- **Chuẩn hóa waveform**: zero-mean, unit-variance (Wav2Vec2 yêu cầu).

### 4.4 Nguồn nhãn

RAVDESS (7 lớp) + CREMA-D (6 lớp, thiếu surprise) + ASVP-ESD (bù surprise/contempt/boredom/excited).
Xem `ASVP_MAP` trong `src/data/make_splits.py`.

## 5. Late Fusion

- **Công thức**: `p_fused = w_face·p_face + w_audio·p_audio`, sau đó chuẩn hóa tổng bằng 1.
- **Căn lớp**: cả 2 nhánh đều `[10]` cùng thứ tự → `_align_probs` căn theo `min`.
- **Hàm**: `fuse_probs(p_face, p_audio, w_face, w_audio)` và `predict_fused(...)` trong `src/models/fusion.py`.
- **Tune trọng số**: `tune_on_val: true` trong `model_config.yaml`, học trên val ở giai đoạn eval.
- **Vì sao late fusion**: 2 modalities học tốc độ khác nhau, train riêng ổn định hơn early fusion;
  dễ ablation mặt đơn / tiếng đơn / fusion; thêm nhánh mới chỉ cần thêm trọng số.

## 6. Config kiến trúc

File `configs/model_config.yaml`:

```yaml
face:
  variant: resnet50_gray          # resnet50_gray | resnet50_gray_nopretrain
                                    # | efficientnet_b0_gray | efficientnet_b2_gray
                                    # | vit_small_gray
  in_channels: 1
  num_classes: 10
  pretrained: true
audio:
  variant: cnn_mel_4blocks        # cnn_mel_4blocks | bilstm_mel
                                    # | wav2vec2_base | wav2vec2_base_finetune
  in_channels: 1
  num_classes: 10
  dropout: 0.3
  # Rieng cho wav2vec2:
  wav2vec2:
    model_name: facebook/wav2vec2-base
    freeze_feature_encoder: true
    sample_rate: 16000
fusion:
  method: weighted_average
  w_face: 0.5
  w_audio: 0.5
  tune_on_val: true
```

Số lớp nằm trong config, không hardcode trong code. `build_model(branch, variant, ...)` đọc từ config.

## 7. Kiểm tra nhanh

```bash
pytest tests/unit -q
python -m src.models              # forward 1 batch giả cho TẤT CẢ variant, in shape + số tham số
python -m src.models --variant vit_small_gray --branch face
```

Forward 1 batch phải đúng shape `[B,10]` cho mọi variant. Test suite kiểm tra:
fusion 10 lớp, fusion tương thích ckpt 7 lớp, fusion cùng shape, forward từng variant,
shape SpecAugment, label range.

## 8. Giới hạn và hướng nâng cấp

- Chỉ ảnh xám 48x48 — ViT pretrained ở 224px nên ở 48px hiệu quả hơn CNN.
- Chỉ WAV 16 kHz mono 4s, chưa chịu nhiễu nền lớn.
- Ảnh lớp mới (contempt/boredom/excited) đến từ nguồn ngoài FER2013, khác domain;
  `excited` là proxy từ ảnh `happy`.
- Wav2Vec2 cần mạng để tải trọng số và rất nặng trên CPU.
- Fusion tuyến tính đơn giản, chưa học attention theo mẫu.
- Hướng nâng cấp: SpecAugment mạnh hơn, học trọng số fusion trên val, ensemble nhiều seed.
