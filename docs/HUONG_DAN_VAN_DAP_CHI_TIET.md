# Tài liệu vấn đáp: từ DỮ LIỆU → MÔ HÌNH → ĐÁNH GIÁ

> Mục đích: một tài liệu duyet nhanh để trả lời thầy khi được hỏi “project làm gì, xử lý dữ liệu thế nào, huấn luyện ra sao, đánh giá kết quả bằng gì, vì sao chọn thiết kế đó”. Nội dung được đối chiếu trực tiếp với code/config trong repo, không chỉ đọc báo cáo.
>
> Phạm vi: hệ thống **nhận diện cảm xúc đa phương thức** (khuôn mặt + giọng nói), **7 lớp**, **đúng 2 model**, dùng **late fusion**.

---

## 0. Tóm tắt 60 giây (nếu thầy hỏi “tổng thể project của em làm gì?”)

Em xây dựng hệ thống phân loại 7 cảm xúc: `angry, disgust, fear, happy, sad, surprise, neutral`.

- Nhánh **mặt**: ảnh xám 48×48 → chuẩn hóa → nội suy 96×96 → **ResNet-18 1 kênh** → xác suất 7 lớp.
- Nhánh **tiếng**: WAV 16 kHz → cắt/pad 4 giây → **log-mel 128×128** → **CNN VGG-style 4 khối** → xác suất 7 lớp.
- **Late fusion**: gộp xác suất hai nhánh bằng **trung bình nhân (geometric)**, `w_face = 0.5`, trọng số chọn trên tập **val**, lấy `argmax` ra nhãn cuối cùng.

Kết quả chính: mặt **71,21%**, tiếng **64,80%**, fusion **82,92%** (trên tập ghép cặp 20 seeds). Điểm mạnh là fusion hơn nhánh đơn tốt nhất **+11,18 điểm**. Điểm cần nói rõ: tập fusion là **ghép cặp giả lập** (ảnh và tiếng từ hai bộ dữ liệu độc lập, không cùng người), và nhánh tiếng **chưa đạt ngưỡng 0,70** do **domain shift giữa 3 corpus**.

---

## 1. Sơ đồ tổng quát (có thể vẽ lại trên bảng khi trả lời)

```text
[FER2013 / face_10k]  →  ảnh xám 48×48  →  augment + normalize  →  ResNet-18 (1 kênh, 96×96)  →  p_face[7]
                                                                                                       ┐
[RAVDESS + CREMA-D + ASVP-ESD] → WAV 16 kHz → mel 128×128 → SpecAugment + normalize → VGG4 CNN → p_audio[7] ├→ geometric fusion → emotion + confidence
                                                                                                       ┘

Quy trình chuẩn: RAW → PROCESSED → SPLITS → TRAIN → PROBS/LOGS → EVAL → metrics.json/report.html → DEMO
```

---

## 2. Bước 1 — Định nghĩa bài toán và thang nhãn

### Câu hỏi thường gặp
**“Tại sao 7 lớp? Có phải FER2013 có 7 lớp không?”**
- FER2013 gốc có 7 lớp cơ bản. Dataset_audio gộp từ RAVDESS/CREMA-D/ASVP cũng ánh xạ về cùng 7 lớp này.
- Project từng thử 10 lớp (thêm `contempt, boredom, excited`) nhưng đã **loại** vì dữ liệu 3 lớp mở rộng không đáng tin (`excited` ở mặt chỉ là proxy từ `happy`). Checkpoint cuối cùng là 7 lớp, web UI cũng 7 lớp. Xem `docs/decisions.md`.

### Thứ tự nhãn dùng chung (`src/data/labels.py`)
| ID | Nhãn | Tiếng Việt |
|---:|---|---|
| 0 | angry | Giận dữ |
| 1 | disgust | Ghê tởm |
| 2 | fear | Sợ hãi |
| 3 | happy | Vui vẻ |
| 4 | sad | Buồn |
| 5 | surprise | Ngạc nhiên |
| 6 | neutral | Trung tính |

> Cả hai nhánh dùng cùng thứ tự này. Code fusion chỉ cắt/căn về `min(num_classes)` nếu checkpoint cũ lệch, còn 7 vs 7 thì giữ nguyên.

---

## 3. Bước 2 — Dữ liệu mặt (Face)

### 3.1 Nguồn và tập đang dùng
- Nguồn EDA gốc: `data/raw/fer2013.csv` (35.887 mẫu, mất cân bằng; `disgust` rất ít).
- **Nguồn checkpoint hiện tại**: bộ `face_10k` cân bằng, tạo bởi `scripts/prepare_data10k.py`, sau đó lọc về 7 lớp.
- Số liệu thực (`results/runs/20261202-055803/data_summary.json`):

| Split | Số mẫu | Mỗi lớp |
|---|---:|---:|
| train | 49.000 | 7.000 |
| val | 10.500 | 1.500 |
| test | 10.500 | 1.500 |

### 3.2 Tiền xử lý (khi train — `src/data/datasets.py`)
1. Đọc ảnh xám 48×48 (`uint8 0..255`) từ cột `pixels` hoặc filepath.
2. Chia 255 → `[0,1]`, thêm chiều kênh → `[1,48,48]`.
3. Tính **mean/std trên tập train** (không dùng val/test) → chuẩn hóa Z-score.
   - Giá trị checkpoint: `mean = 0,4597`, `std = 0,2667`.
   - (`MODEL_WORKFLOW.md` có nêu bộ số cũ `0,508/0,255` của lần train khác; khi trả lời nên dùng số của checkpoint hiện tại).
4. Augment **chỉ khi train**: lật ngang, xoay ±10°, dịch ±5%, random erasing 25%.
5. Val/test: **không augment**, resize/chuẩn hóa cố định để metric lặp lại.

### 3.3 “Tại sao transform trong `src/data/transforms.py` lại normalize 0,5/0,5?”
- Đây là API evaluate/dataloader hiện hành (`TrainFaceTransform`, `build_val_face_transform`) dùng cho path mới.
- Checkpoint thật lưu mean/std riêng trong `best.pt`; `src/evaluation/data.py` ưu tiên đọc mean/std từ `ckpt`. Khi trả lời, nhấn mạnh nguyên tắc: **mọi chuẩn hóa phải lấy từ checkpoint/config, không hardcode tùy tiện**.

---

## 4. Bước 3 — Dữ liệu tiếng (Audio)

### 4.1 Nguồn và số liệu
| Corpus | Số WAV | Ghi chú |
|---|---:|---|
| RAVDESS | 1.440 | 24 speaker |
| CREMA-D | 7.442 | 91 speaker, **không có surprise** |
| ASVP-ESD | 12.227 | giữ 6/13 mã khớp 7 lớp; bù `surprise` |

Tổng **21.109 mẫu**, **246 speaker**.

| Split | Số mẫu | Speaker |
|---|---:|---:|
| train | 14.457 | 172 |
| val | 3.200 | 36 |
| test | 3.452 | 38 |

### 4.2 Ánh xạ nhãn (`src/data/make_splits.py`)
- RAVDESS: `01/02 → neutral`, `03 happy`, `04 sad`, `05 angry`, `06 fear`, `07 disgust`, `08 surprised`.
- CREMA-D: `ANG/DIS/FEA/HAP/SAD/NEU` → 0/1/2/3/4/6 (không có 5).
- ASVP: `02 neutral, 03 happy, 04 sad, 05 angry, 06 fear, 08 surprise`; bỏ các mã boredom/contempt/excited/pleasure/pain/disappointment/breath.

### 4.3 Chống rò rỉ speaker
`src/data/split.py::make_audio_splits` chia theo **speaker**, không chia ngẫu nhiên từng file. Seed 42. Cùng một speaker không xuất hiện ở cả train/val/test → tránh leakage.

### 4.4 Mel-spectrogram — quy ước bắt buộc (`src/data/mel.py`)
- Resample về **16 kHz mono**, cắt/pad **4,0 giây**.
- `librosa.feature.melspectrogram(n_fft=2048, hop_length=512, n_mels=128)`.
- `librosa.power_to_db(ref=np.max, top_db=80)` → miền **[-80, 0] dB**.
- Cắt/pad trục thời gian về đúng **128 cột** → ma trận `128×128`.
- Chuẩn hóa global theo train: `mean = -58,3231`, `std = 21,0296`.

> **Điểm hay bị hỏi:** “Sao em nhấn mạnh mel?” — Vì repo từng có nhiều đường sinh mel khác nhau (torchaudio `ref=1.0` cho max +18 dB, lệch tới 18,7 dB so với checkpoint). Model không crash, chỉ accuracy tụt âm thầm. Giờ mọi đường đều gọi chung `src/data/mel.py`; có test `tests/unit/test_mel_standard.py` chống tái phát. Web client (`melSpectrogram128.ts`) cũng khớp tuyệt đối.

### 4.5 Augment tiếng
Chỉ bật khi train: **SpecAugment** che dải tần (tối đa 24 hàng) và đoạn thời gian (tối đa 32 cột), `n_masks=2`. Mục đích: xóa nhiễu đặc trưng phòng thu/micro, bắt model học quy luật ngữ điệu cảm xúc thay vì “nhận diện bộ thu âm”.

---

## 5. Bước 4 — Chia tập & loader

### Lệnh tạo splits
```bash
python -m src.data.make_splits
python scripts/prepare_data10k.py --root <data_root>
```

### File đầu ra
- `data/splits/face_{train,val,test}.csv`
- `data/splits/audio_{train,val,test}.csv` / `audio_*_proc.csv` (có `mel_path`, `speaker`, `source`).

### Dataset API
- `FaceDataset` → `{"image": [1,48,48], "label": 0..6}`.
- `AudioDataset` → `{"mel": [1,128,128], "label": 0..6}` (hoặc `mode="waveform"` cho thử nghiệm Wav2Vec2, nhưng **không dùng** trong 2 model cuối).

---

## 6. Bước 5 — Model

### 6.1 FaceCNN — ResNet-18 1 kênh (`src/models/architectures.py`)
- Backbone ResNet-18, ImageNet pretrained.
- `conv1`: đổi 3 kênh RGB → 1 kênh grayscale bằng trung bình trọng số RGB.
- `forward`: nếu input không phải 96×96 thì `F.interpolate(..., mode="bilinear")` lên 96×96.
- Head: `Dropout(0.35) → Linear(512→7)`.
- Tham số: **11.173.831**.
- Output: logits `[B,7]` → softmax → `p_face`.

**Câu trả lời ngắn:** “Vì sao nội suy 48→96?” — ResNet thu nhỏ không gian 32 lần; 48×48 chỉ còn lưới ~2×2 ở tầng sâu, 96×96 giữ được ~3×3, bảo toàn vi biểu cảm và khớp trường tiếp nhận của filter ImageNet.

### 6.2 AudioCNN — VGG-style 4 khối
- 4 khối: `Conv3x3 → BN → ReLU → Conv3x3 → BN → ReLU → MaxPool2`, kênh `1→32→64→128→256`.
- Kích thước: `128→64→32→16→8`.
- `AdaptiveAvgPool2d(1)` → vector 256.
- Head: `Flatten → Dropout(0.45) → Linear(256,128) → ReLU → Dropout(0.45) → Linear(128,7)`.
- Tham số: **1.206.439**.
- Output: logits `[B,7]` → softmax → `p_audio`.

**Câu trả lời ngắn:** “Vì sao không dùng Wav2Vec2/LSTM?” — Đã từng có biến thể nhưng bị loại để chốt **đúng 2 model**; VGG4 gọn, huấn luyện từ scratch đủ với 21k mẫu và chạy realtime nhanh.

### 6.3 Late fusion (`src/models/fusion.py`)
Công thức hiện tại (`method: geometric`):

```text
ℓ_c = w ln(p_face,c) + (1-w) ln(p_audio,c)
p_final,c = exp(ℓ_c - max_j ℓ_j) / Σ_j exp(ℓ_j - max_j ℓ_j)
```

- `w_face = 0,5`, `w_audio = 0,5`.
- `arithmetic` vẫn được hỗ trợ để ablation, nhưng config cuối dùng `geometric`.
- Geometric = product-of-experts trên miền log: một nhánh rất tự tin nhưng sai sẽ bị nhánh kia kéo lại; thường ít “nuốt” xác suất hơn average khi phân bố lệch.

**Câu trả lời ngắn:** “Vì sao late fusion?” — Hai modality tốc độ học/độ nhiễu khác nhau; train riêng ổn định, dễ ablation (mặt/tiếng/fusion), dễ thêm nhánh. Early fusion cần căn khung thời gian và dễ bị nhánh mạnh lấn át.

---

## 7. Bước 6 — Huấn luyện

### Lệnh (`configs/face.yaml`, `configs/audio.yaml`)
```bash
python -m src.training.train_cli --config configs/face.yaml  --set data_root=<root>
python -m src.training.train_cli --config configs/audio.yaml --set data_root=<root>
```

### Cấu hình đã khớp checkpoint
| Tham số | Face | Audio |
|---|---|---|
| epochs | 20 (best epoch 19) | 60 (best epoch 56) |
| batch_size | 128 | 64 |
| lr | 1e-4 | 1e-3 |
| weight_decay | 5e-4 | 1e-3 |
| optimizer | AdamW | AdamW |
| class_weight | none (đã cân bằng) | inv_sqrt |
| dropout | 0.35 | 0.45 |
| input_size | 96 | — |
| SpecAugment | — | freq 24 / time 32 |

Mặc định chung (`src/config_runtime.py`): warmup 3 epoch, cosine LR, `min_lr_ratio=0.01`, `label_smoothing=0.1`, `grad_clip=1.0`, AMP trên CUDA, early stopping theo `val_macro_f1` (patience 12), seed 42.

### Vòng lặp 1 epoch (`src/training/trainer_legacy.py`)
1. `model.train()`, shuffle train, AMP nếu CUDA.
2. Forward → `CrossEntropyLoss(weight=class_weight, label_smoothing=0.1)`.
3. `GradScaler.backward()` → `unscale_` → `clip_grad_norm_(1.0)`.
4. `optimizer.step()` → `scheduler.step()` → `scaler.update()`.
5. Log mỗi 50 step: loss, batch_acc, lr, grad_norm.
6. Hết epoch: predict val (không aug, không grad) → tính `loss/acc/macro_f1/bal_acc`.
7. Nếu `val_macro_f1` cải thiện → lưu `best.pt` (kèm `cfg/mean/std/num_classes`). Luôn lưu `last.pt` để `--resume`.
8. Cuối train: nạp lại `best.pt`, đánh giá val/test, ghi `results.json`, `probs_*.npy`, `labels_*.npy`, `confusion_*.csv/png`, `epochs.csv`, `per_class.csv`, `params.csv`, `steps.csv`.

**Câu trả lời ngắn:** “Checkpoint lưu theo metric nào?” — Theo `val_macro_f1`; không dùng test để chọn model. Test chỉ đọc ở bước eval cuối.

---

## 8. Bước 7 — Đánh giá

### 8.1 Hai lớp đánh giá (`docs/evaluation.md`)
- **Model level**: accuracy, macro-F1, confusion matrix, per-class precision/recall/F1, top-2 accuracy, inference latency.
- **Pipeline level**: ghép cặp face/audio, fusion, latency end-to-end, đối chiếu ngưỡng trong `configs/eval_config.yaml`.

### 8.2 Lệnh
```bash
python -m src.evaluation \
  --face-ckpt <face_best.pt> --face-test-csv data/splits/face_test.csv \
  --audio-ckpt <audio_best.pt> --audio-test-csv data/splits/audio_test_proc.csv \
  --data-root <root> --run-dir results/runs/<ts>
```

CLI tự suy `num_classes` từ shape checkpoint (`backbone.fc.1.weight` / `head.5.weight`) — **không hardcode 7/10**. Ngưỡng đọc từ YAML, không hardcode trong code.

### 8.3 Fusion được đánh giá thế nào?
- Vì ảnh và tiếng đến từ bộ dữ liệu **độc lập**, không có cặp “cùng một người”, code ghép ngẫu nhiên **cùng nhãn**: mỗi lớp lấy `n = min(n_face, n_audio)` cặp, không lặp, seed cố định.
- Quét `w_face ∈ {0,0.1,...,1}`, chọn `w` có **val macro-F1 cao nhất**, rồi báo test.
- Lặp **20 seeds** để lấy `mean ± std`.
- `src/evaluation/fuse_cli.py` và `src/models/fusion.py` dùng chung một logic; `src/evaluation/__main__.py` gọi `fuse_probs`.

> ⚠️ **Câu trả lời trung thực bắt buộc:** đây là **ghép cặp giả lập**. Lỗi của hai nhánh mang tính độc lập nên lợi ích fusion đo được có xu hướng **cao hơn** dữ liệu thật (cùng người, lỗi tương quan). Phải nêu trong báo cáo; code đã ghi `PAIRING_NOTE` vào `metrics.json`.

### 8.4 Ngưỡng (`configs/eval_config.yaml`)
| Metric | Target |
|---|---:|
| Face accuracy | ≥ 0,65 |
| Audio accuracy | ≥ 0,70 |
| Fusion accuracy | ≥ 0,70 |
| Fusion hơn nhánh đơn tốt nhất | ≥ +0,03 |
| Latency end-to-end | ≤ 200 ms |

### 8.5 Kết quả thực
| Nhánh | Test accuracy | Test macro-F1 | Kết luận |
|---|---:|---:|---|
| Face (ResNet-18 96×96) | **0,7121** | **0,7140** | ✅ đạt |
| Audio (VGG4 128×128) | **0,6480** | **0,6411** | accuracy ❌ thiếu 5,2 điểm; macro-F1 ✅ |
| Fusion geometric `w=0,5` | **0,8292 ± 0,0047** | **0,8258 ± 0,0046** | ✅ đạt |
| Chỉ mặt (cùng tập ghép cặp) | 0,7174 | 0,7154 | baseline so sánh |
| Chỉ tiếng (cùng tập ghép cặp) | 0,6480 | 0,6411 | baseline so sánh |

Fusion hơn nhánh đơn tốt nhất: `0,8292 − 0,7174 = +0,1118` (yêu cầu +0,03).

F1 từng lớp của fusion: happy 0,900 · surprise 0,908 · angry 0,830 · disgust 0,822 · neutral 0,791 · fear 0,773 · sad 0,756.

### 8.6 Vì sao nhánh tiếng chưa 0,70? (câu hỏi rất dễ bị hỏi)
Chẩn đoán ngày 2026-12-04 (`docs/evaluation.md` mục 7d):
- Không phải overfit nặng: train acc 0,8192 vs val 0,6611 (gap 15,8 điểm), train loss vẫn giảm.
- Không phải lớp chết: F1 7 lớp đều 0,589–0,704.
- Best epoch 56/60, LR đã về ~1e-5 → học ngừng hiệu quả.
- **Nguyên nhân chính: domain shift giữa 3 corpus.**

| Nguồn | Test acc |
|---|---:|
| ASVP-ESD | 70,57% |
| CREMA-D | 59,26% |
| RAVDESS | 57,50% (chỉ 120 mẫu) |

Hướng khắc phục theo thứ tự ưu tiên: augmentation mô phỏng điều kiện ghi âm (gain, nhiễu, pitch/speed) → train lâu hơn/LR cao hơn → tăng `label_smoothing` 0,1→0,15–0,2 → mới đổi kiến trúc. Không nên chỉ “đổi model” khi dữ liệu là nút thắt.

### 8.7 Output đọc kết quả
- `results.json`: output **train** (schema `branch/best_epoch/best_val/splits`).
- `metrics.json`: output **eval** (schema `branches/fusion/e2e_latency_ms`). `visualize_html` ưu tiên `metrics.json`, fallback `results.json`.
- `report.html`: ≈256 KB, offline, 0 URL ngoài.

---

## 9. Bước 8 — Visualize & Demo (nếu thầy hỏi “kết quả trình bày thế nào?”)

```bash
python -m src.evaluation.visualize --run-dir results/runs/<ts>
python -m src.demo --image <anh> --audio <wav> \
  --face-ckpt <face_best.pt> --audio-ckpt <audio_best.pt>
```

Output: `plots/*.png`, `report.html`, `results/demo/<ts>/result.json + index.html`.

Demo/realtime dùng chung `src/demo/emotion_predictor.py`: phát hiện mặt (YuNet fallback Haar) → crop +10% lề → resize 48×48 → normalize bằng mean/std trong checkpoint → FaceCNN; micro 16 kHz → `wav_sang_mel_128` → AudioCNN → `fuse_probs` → nhãn + confidence. Có làm mượt EMA theo thời gian trong `realtime_app.py`.

Web client `web/` chạy 100% trình duyệt bằng ONNX Runtime Web + MediaPipe, export từ đúng 2 model đã train.

---

## 10. Checklist câu hỏi trắc nghiệm miệng (gợi ý trả lời ngắn)

| Thầy hỏi | Trả lời ngắn |
|---|---|
| Dataset mặt dùng gì? | Bộ cân bằng `face_10k` 49k/10,5k/10,5k, ảnh xám 48×48; FER2013 gốc chỉ là EDA. |
| Dataset tiếng dùng gì? | RAVDESS + CREMA-D + ASVP-ESD = 21.109 WAV, 246 speaker, split theo speaker. |
| Tại sao split theo speaker? | Tránh leakage: cùng speaker không ở cả train/test. |
| Mel tham số gì? | 16 kHz, `n_fft=2048`, `hop=512`, `n_mels=128`, `ref=max`, `top_db=80`, 128 khung, [-80,0] dB. |
| Tại sao chuẩn hóamel quan trọng? | Lệch quy ước làm accuracy tụt âm thầm; đã gom về `src/data/mel.py`. |
| Có bao nhiêu model? | Đúng 2: ResNet-18 grayscale + VGG4 CNN. Fusion không phải model, chỉ gộp xác suất. |
| Tại sao 96×96 cho mặt? | Giữ lưới đặc trưng 3×3 ở tầng sâu thay vì 2×2. |
| Loss gì? | Cross-entropy có trọng số lớp + label smoothing 0,1. Face `none`, audio `inv_sqrt`. |
| Chọn checkpoint theo gì? | `val_macro_f1`, lưu `best.pt`; test giữ kín. |
| Fusion công thức gì? | Trung bình nhân geometric, `w_face=0,5` chọn trên val. |
| Fusion có phải cặp thật không? | Không; ghép ngẫu nhiên cùng nhánh, phải ghi rõ hạn chế. |
| Kết quả fusion? | 82,92% ± 0,47, macro-F1 82,58% ± 0,46, hơn +11,18 điểm. |
| Nhánh tiếng đạt chưa? | Accuracy 64,80% chưa đạt 70%; nguyên nhân domain shift 3 corpus. |
| Metric chính? | Accuracy + macro-F1 + confusion matrix/per-class; không báo riêng accuracy. |
| Có tune trọng số trên test không? | Không; chỉ tune `w_face` trên val. |
| Latency đo chưa? | Đã có hàm `measure_latency` với CUDA sync; nhưng chưa đo end-to-end trên GPU lab mục tiêu. |

---

## 11. File/code cần mở khi thầy yêu cầu “chỉ trong code”

| Nội dung | File |
|---|---|
| Nhãn 7 lớp | `src/data/labels.py` |
| Chia split, map corpus | `src/data/make_splits.py`, `src/data/split.py` |
| Mel chuẩn | `src/data/mel.py` |
| Dataset + augment | `src/data/datasets.py`, `src/data/transforms.py`, `src/data/audio_dataset.py` |
| Kiến trúc 2 model | `src/models/architectures.py` |
| Fusion | `src/models/fusion.py` |
| Train config | `configs/face.yaml`, `configs/audio.yaml`, `src/config_runtime.py` |
| Vòng train | `src/training/train_cli.py`, `src/training/trainer_legacy.py` |
| Eval CLI/metric | `src/evaluation/__main__.py`, `src/evaluation/metrics.py`, `src/evaluation/data.py` |
| Fusion eval | `src/evaluation/fuse_cli.py` |
| Ngưỡng | `configs/eval_config.yaml` |
| Báo cáo offline | `src/evaluation/visualize_html.py` |
| Demo/suy luận | `src/demo/emotion_predictor.py`, `src/demo/__main__.py` |
| Web client | `web/src/App.tsx`, `web/src/utils/melSpectrogram128.ts` |

---

## 12. Câu kết khi bảo vệ (nên nói thế này)

> “Em chốt thiết kế 7 lớp với đúng 2 model. Dữ liệu được chia có kiểm soát: mặt cân bằng, tiếng split theo speaker để tránh leakage; tiền xử lý mel được gom về một hàm canonical để khớp tuyệt đối với checkpoint và web client. Huấn luyện dùng val macro-F1 để chọn checkpoint, test chỉ đánh giá một lần cuối. Fusion dùng geometric trên xác suất, trọng số chọn trên val. Kết quả fusion đạt 82,92%, hơn nhánh đơn 11,18 điểm. Em cũng trung thực nêu hai hạn chế: cặp fusion là ghép giả lập và nhánh tiếng chưa đạt 0,70 do domain shift giữa 3 corpus — đây là hướng em ưu tiên cải thiện tiếp.”
