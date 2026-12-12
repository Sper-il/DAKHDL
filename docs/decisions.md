# Decisions — Log quyết định kỹ thuật Emotion Fusion

> Mọi quyết định quan trọng đều ghi ở đây kèm lý do và phương án loại bỏ. Đồng bộ với mục Decisions Log trong `docs/progress_status.md`.

## 1. Khung ghi quyết định
```
[YYYY-MM-DD] Quyết định: <làm gì> | Lý do: <vì sao> | Loại bỏ: <phương án khác>
```

## 2. Quyết định đã chốt

### D-14: Cố định **2 model** — không có nhánh phụ (2026-12-04)
- **Ngày**: 2026-12-04
- **Quyết định**: Hệ thống chỉ dùng **2 model**, mỗi nhánh đúng 1 kiến trúc:
  1. Nhánh mặt — `FaceCNN` = **ResNet-18 1 kênh** (input 48×48 → nội suy 96×96), 11.173.831 tham số.
  2. Nhánh tiếng — `AudioCNN` = **CNN VGG-style 4 khối** Conv-BN-ReLU×2 + MaxPool + GAP (input log-mel 128×128), 1.206.439 tham số.
  Không có model phụ thứ 3, không có nhánh đa đầu (`part_head` 3 vùng giải phẫu, `tone_head` dải tần).
- **Lý do**:
  1. **Đã kiểm chứng từ `state_dict` của `best.pt`**: cả `results/runs/20261202-055803/best.pt` và `results/runs/20261117-063812/best.pt` đều **không có** key `part_head.*` hay `tone_head.*` → checkpoint thực tế chỉ có 2 model đơn giản này.
  2. Thừa model phụ làm tăng độ phức tạp, khó reproduce, và khiến tài liệu mô tả sai so với code (web UI cũ từng ghi "ResNet-18 Vùng Mặt" / "Nhánh dải tần" — đã sửa).
  3. Đề tài yêu cầu "hệ thống đa mô hình" = 2 nhánh modality (mặt + tiếng), không phải nhiều model trên cùng 1 modality.
- **Loại bỏ**: Nhánh giải phẫu 3 vùng (`part_head`); nhánh dải tần & ngữ điệu (`tone_head`); ensemble nhiều backbone; model phụ thứ 3.
- **Hệ quả**: `scripts/export_runs_to_onnx.py` vẫn giữ nhánh kiểm tra `has_part_head`/`has_tone_head` để tương thích ngược với checkpoint cũ, nhưng với checkpoint hiện tại cả hai đều là `False`. Mô tả trong `docs/models.md`, `docs/architecture.md`, `README.md` và UI web (`FaceScannerCard.tsx`) được đồng bộ theo quyết định này.

### D-15: Sửa config cho khớp giá trị checkpoint (2026-12-04)
- **Ngày**: 2026-12-04
- **Quyết định**:
  1. `configs/model_config.yaml`: `fusion.method: weighted_average` → **`geometric`** (giá trị cũ không hợp lệ vì `fuse_probs` chỉ nhận `arithmetic` | `geometric` → sẽ raise `ValueError`).
  2. `configs/face.yaml`: `input_size: 48` → **`96`**, `dropout: 0.2` → **`0.35`** (khớp `ckpt["cfg"]["model"]` của run `20261202-055803`).
  3. `configs/audio.yaml`: `dropout: 0.3` → **`0.45`** (khớp run `20261117-063812`).
- **Lý do**: Config mặc định lệch với checkpoint đã train sẽ khiến người train lại ra một model khác hẳn mà tưởng là "tiếp nối kết quả cũ". Bước eval/demo vốn đã an toàn (đọc `ckpt["cfg"]["model"]`), nhưng config là nơi người dùng nhìn vào để reproduce.
- **Loại bổ**: Giữ config mặc định 48×48 và coi như "mặc định chung"; ghi chú lệch trong docs (khiến docs không còn bám sát code).

### D-16: Suy ra dataset thật từ `data_summary.json` thay vì mô tả FER2013 gốc (2026-12-04)
- **Ngày**: 2026-12-04
- **Quyết định**: Tài liệu phải nêu **2 bộ dữ liệu khác nhau**:
  1. Nhánh mặt — bộ **cân bằng 10k**: train 49.000 (7.000/lớp) / val 10.500 (1.500/lớp) / test 10.500 (1.500/lớp), chuẩn hóa mean 0,4597 std 0,2667. Tạo bởi `scripts/prepare_data10k.py` từ `data/processed/face_10k/`.
  2. Nhánh tiếng — 21.109 mẫu gộp 3 nguồn, split theo speaker, chuẩn hóa mean -58,3231 std 21,0296.
- **Lý do**: Checkpoint nhánh mặt **không** train trên FER2013 35.887 mẫu. Docs cũ mô tả FER2013 gốc cho cả 2 nhánh → sai lệch với dữ liệu thật, dẫn tới kết luận sai (ví dụ "mất cân bằng lớp" không áp dụng cho checkpoint đang dùng).
- **Loại bổ**: Ghi "35.887 mẫu" cho cả 2 nhánh; giữ EDA FER2013 mà không ghi chú phạm vi (đã giữ, nhưng thêm cảnh báo phạm vi trong `docs/eda.md`).

### D-13: Thu về thang 7 lớp — bỏ 3 lớp mở rộng (2026-12-04)
- **Ngày**: 2026-12-04
- **Quyết định**: Loại bỏ `contempt` (7), `boredom` (8), `excited` (9) khỏi toàn bộ thiết kế. Thang chuẩn còn lại: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6). Cập nhật đồng bộ: `src/data/labels.py`, `src/data/make_splits.py` (`ASVP_MAP` còn 6 mã), `src/data/{face,audio}_dataset.py`, `src/models/architecture.py`, `configs/{model,data}_config.yaml`, `configs/face.yaml`, toàn bộ `web/src/` (`EmotionKey`, `EMOTION_KEYS`, `EMOTION_INFO`, `runtimeModel.ts`, logic AU-boost + pitch-prosody), `web/public/demo_samples/manifest.json`, và 19 file trong `docs/`.
- **Lý do**:
  1. **Checkpoint thực tế là 7 lớp** (`results/runs/*/results.json` → `num_classes: 7`). Thiết kế 10 lớp buộc phải train lại từ đầu cả 2 nhánh.
  2. **Dữ liệu 3 lớp này không đủ tin cậy**: `excited` ở nhánh mặt chỉ là proxy từ ảnh `happy` (AffectNet) — dùng làm nhãn sẽ là nhiễu có hệ thống, không phải ground truth; `boredom` chỉ 358 ảnh; `contempt` không có nguồn ground truth chuẩn ở nhánh mặt.
  3. **Web UI đang hiển thị 10 lớp trong khi model chỉ có 7** → 3 lớp đó luôn nhận xác suất 0, gây hiểu nhầm cho người dùng và người chấm bài.
  4. Bỏ 3 lớp làm **thang khớp hoàn toàn** giữa thiết kế, dữ liệu, checkpoint và giao diện.
- **Loại bỏ**: Giữ thang 10 lớp + train lại 2 nhánh (tốn GPU, vẫn giữ nhãn proxy ở `excited`); giữ UI 10 lớp với model 7 lớp (3 lớp chết, xung đột với `EmotionKey`).
- **Hệ quả**: `src/data/add_face_extra.py` và `configs/face_10c.yaml` bị xoá (chỉ phục vụ 3 lớp mới). Logic AU-boost trên web chuyển sang lớp 7 tương đương: `excited`→`happy`, `contempt`→`disgust`, `boredom`→`neutral`.

### D-01: Cả 2 nhánh dùng thang 7 lớp cơ bản
- **Ngày**: 2026-11-01 (rà soát 2026-11-09; mở rộng 2026-11-15; **thu về 2026-12-04**)
- **Quyết định**: Thang 7 lớp chung: angry (0), disgust (1), fear (2), happy (3), sad (4), surprise (5), neutral (6). Cả 2 nhánh dùng cùng thứ tự label → fusion gộp trực tiếp 7 lớp.
- **Lý do**: Khớp FER2013 (mặt) và RAVDESS/CREMA-D/ASVP-ESD (tiếng); đủ 7 cảm xúc cơ bản, đạt accuracy khả thi trên GPU lab. ASVP-ESD vẫn giữ đóng góp quan trọng cho lớp `surprise` (bù từ 192 lên 1.778 mẫu).
- **Loại bỏ**: 4 cảm xúc gọn (mất điểm đa dạng); giữ đủ 13 nhãn ASVP (4 nhãn pleasure/pain/disappointment/breath không ánh xạ được).

### D-10: Nguồn ảnh cho 3 lớp mới của nhánh mặt — **đã hủy**
- **Ngày**: 2026-11-15 (hủy 2026-12-04, xem D-13)
- **Quyết định (đã hủy)**: contempt (7) từ AffectNet (2.946 ảnh); boredom (8) từ Student Engagement (358 ảnh); excited (9) dùng ảnh `happy` AffectNet làm proxy (600 ảnh).
- **Lý do hủy**: `excited` là proxy từ `happy` → nhãn sai về mặt ngữ nghĩa, đặc biệt khi model đã học được `happy` tốt (7.215 ảnh). Dùng nhãn nhiễu làm nhãn huấn luyện làm giảm hiệu quả hơn là không có lớp đó.
- **Loại bỏ**: Chỉ dùng FER2013 (không có 3 lớp này); thu thập ảnh thật cho excited (tốn thời gian, ngoài scope).

### D-11: `_align_probs` căn theo `min` — giữ nguyên cơ chế
- **Ngày**: 2026-11-15 (cập nhật 2026-12-04)
- **Quyết định**: `_align_probs` dùng `min(len_face, len_audio)` → cả 2 nhánh 7 lớp thì giữ nguyên 7, chỉ fallback về số lớp nhỏ hơn khi gặp checkpoint cũ. Hỗ trợ **cả NumPy lẫn PyTorch** qua cơ chế tự phát hiện kiểu tensor.
- **Lý do**: 2 phân bố đã cùng thang và cùng thứ tự label nên không cần cắt; giữ fallback để không vỡ checkpoint cũ; hỗ trợ 2 backend để cùng một hàm dùng được cho vòng eval (NumPy) và forward lúc train (Torch).
- **Loại bỏ**: Hardcode cắt cứng số lớp, bỏ hẳn `_align_probs` (mất khả năng tương thích ckpt cũ).

### D-12: Suy `num_classes` từ shape checkpoint thay vì hardcode
- **Ngày**: 2026-11-15
- **Quyết định**: `demo/__main__.py` và `evaluation/__main__.py` đọc shape từ `backbone.fc.weight` (mặt) / `head.5.weight` (tiếng) để suy số lớp trước khi `load_state_dict`.
- **Lý do**: Không crash `load_state_dict` khi đổi số lớp; tương thích mọi checkpoint bất kể số lớp.
- **Loại bỏ**: Hardcode `num_classes` ở mọi nơi (vỡ khi đổi số lớp).

### D-02: FER2013 (mặt) + RAVDESS/CREMA-D/ASVP-ESD (tiếng)
- **Ngày**: 2026-11-01 (rà soát 2026-11-09; cập nhật dataset thực tế 2026-12-04, xem D-16)
- **Quyết định**: Nhánh mặt dùng ảnh xám 48×48; nhánh tiếng gộp 3 nguồn 21.109 WAV, 246 speaker (RAVDESS 1.440 + CREMA-D 7.442 + ASVP-ESD 12.227 file dùng được).
  - **Bộ ảnh dùng để train checkpoint thực tế**: tập cân bằng 10k (49.000/10.500/10.500), không phải FER2013 35.887 mẫu — xem D-16.
- **Lý do**: Nhẹ, dễ tải, license nghiên cứu, đủ làm MVP trên GPU lab.
- **Loại bỏ**: AffectNet + IEMOCAP (nặng, license phức tạp, vượt scope MVP).

### D-03: Late fusion gộp xác suất, căn lớp theo `min`
- **Ngày**: 2026-11-01 (rà soát 2026-11-09; cập nhật 2026-11-15)
- **Quyết định**: `p_fused = w_face * p_face_norm + w_audio * p_audio_norm`, căn lớp qua `_align_probs` rồi chuẩn hóa tổng bằng 1. Hiện cả 2 nhánh đều `[7]` → fusion `[7]`.
- **Lý do**: Hai nhánh độc lập dễ train, dễ ablation, đúng yêu cầu đa mô hình; căn lớp giữ shape không vỡ khi 2 nhánh lệch số lớp.
- **Loại bỏ**: Early fusion (khó căn tốc độ học 2 modalities), chỉ làm mặt (không đạt yêu cầu đa mô hình).

### D-04: Local GPU + report.html offline
- **Ngày**: 2026-11-01
- **Quyết định**: Chạy batch offline, báo cáo một file HTML duy nhất không CDN.
- **Lý do**: Chấm bài không cần mạng, ít rủi ro latency, đúng chuẩn skill.
- **Loại bỏ**: Realtime webcam/micro (đã có ở `web/`), Gradio Cloud (phụ thuộc mạng).

### D-05: Train riêng từng nhánh, best theo F1 val
- **Ngày**: 2026-11-01
- **Quyết định**: Trainer riêng face/audio, early stopping theo `val_f1_macro`.
- **Lý do**: Ổn định hơn train chung, chống mất cân bằng lớp disgust, reproduce từ config + seed 42.
- **Loại bỏ**: Train chung 2 nhánh (lệch gradient), chọn best theo loss train (dễ overfit).

### D-06: Split tiếng theo speaker, seed 42
- **Ngày**: 2026-11-01 (rà soát 2026-11-09; cập nhật 2026-12-04)
- **Quyết định**: Audio split theo speaker gộp 3 nguồn (train 14.457 / 172 speaker, val 3.200 / 36 speaker, test 3.452 / 38 speaker). Mặt dùng bộ cân bằng 10k (49.000 / 10.500 / 10.500 — xem D-16); theo FER2013 gốc thì giữ cột `Usage` (28.709 / 3.589 / 3.589). Giao speaker train/val/test rỗng.
- **Lý do**: Chống leakage speaker, split cố định bằng file CSV trong `data/splits/`.
- **Loại bỏ**: Split random thuần (leakage speaker làm metric ảo).

### D-08: ASVP-ESD lấy bản Kaggle, mã cảm xúc ở token thứ 3
- **Ngày**: 2026-11-09
- **Quyết định**: Dùng bản Kaggle `dejolilandry/asvpesdspeech-nonspeech-emotional-utterances` (13.964 WAV `Audio/` + `Bonus/`), mã cảm xúc đọc ở token thứ 3 dạng `03-<01 Speech|02 NonSpeech>-<01..13>-...`, chỉ giữ 6 mã khớp thang 7 lớp (02, 03, 04, 05, 06, 08).
- **Lý do**: Script Hugging Face `EdwardLin2023/ASVP_ESD` đã deprecated (`load_dataset` báo lỗi), bản Kaggle đọc được offline và đủ 12.227 file dùng được.
- **Loại bỏ**: Tải qua `datasets.load_dataset` (lỗi script deprecated), đọc mã ở 2 ký tự đầu (sai với format Kaggle).

### D-09: Đọc mel nhanh qua `audio_*_proc.csv`
- **Ngày**: 2026-11-09
- **Quyết định**: Train đọc mel `.npy` có sẵn qua cột `mel_path`, không đọc WAV on-the-fly bằng librosa lúc train.
- **Lý do**: Nhanh hơn, không phụ thuộc librosa lúc train, đã kiểm chứng thiếu 0/21.109 file.

### D-07: Mọi tài liệu nằm trong docs/, root chỉ giữ README.md
- **Ngày**: 2026-11-01
- **Quyết định**: Toàn bộ file `.md` của project đều nằm trong `docs/`.
- **Lý do**: Gọn root, dễ nộp bài, khớp quy ước người dùng chốt.
- **Loại bỏ**: Rải file `.md` ở root và `data/README.md` (khó tìm, dễ sót link).

### D-14: Cấu trúc repo theo `templates/folder-structure.md`
- **Ngày**: 2026-12-04
- **Quyết định**: `src/{data,models,training,evaluation,demo}` + `configs/` + `results/runs/<ts>/` + `docs/` + `tests/{unit,integration}`; `web/` giữ làm client React duy nhất; `Run/` → `results/runs/<ts>/`.
- **Lý do**: Skill quy định mỗi module một thư mục; docs phải cập nhật theo code.
- **Loại bỏ**: Giữ mọi script ở gốc repo (rối, khó tìm).

### D-15: Tái dùng code đã có thay vì viết lại
- **Ngày**: 2026-12-04
- **Quyết định**: Giữ cả `trainer.py` (chuẩn skill) và `trainer_legacy.py` (đã train thật), `metrics.py` (PyTorch) và `metrics_legacy.py` (NumPy).
- **Lý do**: Hai bộ khác kiểu API — `trainer_legacy` ghi log từng tham số, `metrics_legacy` dùng trong vòng train; xoá đi sẽ mất kết quả đã đạt.
- **Loại bỏ**: Viết đè lên (mất công sức đã có).

### D-16: `main` bị loại, `test-demo` là nhánh chính
- **Ngày**: 2026-12-04
- **Quyết định**: Gộp nội dung `main` vào `test-demo`, sau đó trỏ `main` về cùng commit. Nhánh cũ giữ lại ở `main-archive-backup` (03edf43).
- **Lý do**: Nhánh `main` thiếu toàn bộ web client (88 file) và thiếu code đã train thật.
- **Loại bỏ**: Giữ cả 2 nhánh song song (nhánh `main` không chạy được).

## 3. Quyết định đang mở
- Trọng số fusion để 0,5/0,5 hay học trên val (`tune_on_val: true`)?
- Ngưỡng pass fusion ≥ 0,70 có cần hạ sau baseline không?
- Có làm nhánh realtime webcam/micro ở W5 hay giữ ở Could (đã có bản `web/`)?
- Có cần thu thập dữ liệu thật cho các lớp cảm xúc mở rộng trong tương lai không (nếu muốn mở rộng lại thang)?

### D-17: Dọn file thừa và chuyển script gốc vào `src/` (2026-12-04)

- **Bối cảnh**: Sau khi tái cấu trúc theo skill (D-14), repo còn nhiều file thừa: `web/scripts/` là bản sao cũ (8/11 file trùng lặp byte-for-byte với `scripts/`), `plan_remaining.md` ở gốc trùng `docs/plan_remaining.md`, `Run/` (195 MB) trùng `results/runs/`, và 4 script gốc (`train.py`, `evaluate.py`, `fuse_eval.py`, `app_realtime_fusion.py`) nằm sai chỗ theo convention skill.
- **Quyết định**: Xóa `web/scripts/`, `plan_remaining.md` (gốc), `configs/audio_datviet*.yaml` (thang 4 lớp đã bỏ) và `Run/`. Chuyển script gốc vào module tương ứng: `train.py` → `src/training/train_cli.py`, `evaluate.py` → `src/evaluation/evaluate_cli.py`, `fuse_eval.py` → `src/evaluation/fuse_cli.py`, `app_realtime_fusion.py` → `src/demo/realtime_app.py`, `emotion_predictor.py` → `src/demo/emotion_predictor.py`. Sửa import sang tương đối và cập nhật đường dẫn trong `README.md`, `MODEL_WORKFLOW.md`, `docs/AI_Usage.md`, `scripts/smoke_test.sh`, `notebooks/train_colab.ipynb`.
- **Lý do**: Một nguồn sự thật duy nhất cho mỗi script; bản sao cũ dễ gây sửa nhầm; `Run/` tốn 195 MB cho checkpoint đã có bản sao ở `results/runs/`.
- **Hệ quả**: Lệnh chạy đổi từ `python train.py` sang `python -m src.training.train_cli`.
- **Sửa kèm**: `opencv-python >= 5.0` đã bỏ `cv2.CascadeClassifier` — `src/demo/realtime_app.py` và `src/demo/emotion_predictor.py` chuyển sang `FaceDetectorYN` (YuNet) với fallback Haar cho bản OpenCV cũ.

### D-18: Đồng bộ toàn bộ siêu tham số train với checkpoint (2026-12-04)
- **Quyết định**: Sửa `configs/face.yaml` và `configs/audio.yaml` cho khớp **100%** `ckpt["cfg"]` của run đã train:
  - `configs/face.yaml`: `input_size 48 → 96`, `dropout 0.2 → 0.35`, `lr 0.001 → 0.0001`, `weight_decay → 0.0005`, `class_weight inv_sqrt → none`, `epochs 60 → 20`.
  - `configs/audio.yaml`: `dropout 0.3 → 0.45`, `weight_decay → 0.001`, `augment.freq_mask 16 → 24`, `augment.time_mask 24 → 32`.
  - `configs/model_config.yaml`: thêm `face.input_size: 96`, `face.dropout: 0.35`, `audio.dropout: 0.45`.
  - `src/training/__main__.py`: truyền `input_size` cho `build_model` (trước đó face luôn train 48×48).
- **Lý do**: Train lại từ config sẽ ra **đúng kiến trúc** của checkpoint gốc. Trước đó chỉ config khởi tạo sai (mặt 48×48, dropout 0.3) và augment audio yếu hơn checkpoint.
- **Kiểm chứng**: `load_state_dict(ckpt["model"], strict=False)` → **missing=0, unexpected=0** cho cả 2 nhánh; tham số mặt 11.173.831, tiếng 1.206.439.

### D-19: Chuẩn hóa quy ước Mel-spectrogram — 1 hàm canonical cho toàn project (2026-12-04)
- **Bối cảnh**: Repo có **nhiều quy ước mel xung đột**. Đo trực tiếp trên `data/processed/demo/voice_01_label6.wav`:
  - `src/data/make_processed.py` (librosa `power_to_db(ref=max)`): min **-80,0 dB** → **đúng** (nguồn tạo 21.109 mel của checkpoint audio).
  - `web/src/utils/melSpectrogram128.ts` (librosa, `n_fft=2048`, `hop=512`, `top_db=80`): min **-80,0 dB**, khớp **tuyệt đối** với dòng trên (`max_abs_diff = 0.000000`).
  - `scripts/prepare_datviet.py` + `prepare_data10k.py` (torchaudio `MelSpectrogram(n_fft=1024)` + `AmplitudeToDB(top_db=80)`): min **-61,9 dB** → **sai chuẩn**.
  - `src/demo/realtime_app.py` + `emotion_predictor.py` (torchaudio `n_fft=1024`, `AmplitudeToDB` mặc định `ref=1.0` **không** phải `ref=max`): giá trị max là **+18 dB** thay vì **0 dB** → lệch trung bình **18,7 dB**, cực đại **66 dB** → **accuracy realtime suy giảm âm thầm**.
- **Quyết định**:
  1. Tạo **`src/data/mel.py`** — hàm canonical `wav_sang_mel_128()` / `chuan_hoa_mel_128()` (librosa, `n_fft=2048`, `hop=512`, `n_mels=128`, `power_to_db(ref=max, top_db=80)` → giá trị trong **[-80, 0] dB**).
  2. **Tất cả** đường sinh mel trong repo gọi chung hàm này: `make_processed.py`, `audio_dataset.py`, `scripts/prepare_datviet.py`, `scripts/prepare_data10k.py`, `src/demo/__main__.py`, `src/demo/realtime_app.py`, `src/demo/emotion_predictor.py`.
  3. Xóa mọi import `torchaudio` khỏi repo.
  4. Thêm `librosa`, `scipy`, `soundfile` vào `requirements.txt` (trước đó **thiếu** `librosa` → cài từ scratch sẽ crash `make_processed.py`).
  5. Thêm `tests/unit/test_mel_standard.py` (11 test) chống tái phát.
- **Lý do**: Mel sai chuẩn làm model hỏng **âm thầm** — không lỗi, không crash, chỉ accuracy rớt. Riêng đường realtime lệch 18,7 dB là nguồn sai lệch rõ ràng nhất vì nó đưa phổ hoàn toàn khác vào **cùng một checkpoint**.
- **Kiểm chứng**: `wav_sang_mel_128` khớp **tuyệt đối** (`max_abs_diff = 0.000000`) với cách tính gốc của checkpoint, với web client, và với mọi đường trong repo. `realtime_app.am_thanh_sang_tensor` khớp tuyệt đối sau khi áp cùng công thức chuẩn hóa của checkpoint.
- **Hệ quả**: Đã ghi bằng mục 4b trong `docs/data.md`.

### D-20: Không tự huyễn claim "đã triển khai" cho khối T (2026-12-04)
- **Bối cảnh**: `docs/plan_remaining.md` và `docs/training.md` hướng dẫn `python -m src.training tune ...` và bảng "Files cần viết/sửa" ghi `src/models/architectures.py` / `src/models/architecture.py` / `src/training/__main__.py` là **"✅ Sửa xong"**.
- **Kiểm chứng trực tiếp**: không có tham số `variant` trong `architectures.py` / `architecture.py`; không có `mobilenet_v2`, `small_cnn`, `n_blocks`; `src/training/__main__.py` không có subcommand `tune`.
- **Quyết định**: Đính chính tất cả claim đó thành **"⏳ Chưa làm"** và đánh dấu các lệnh `tune` là **đặc tả thiết kế, không phải lệnh chạy được**.
- **Lý do**: Claim sai làm người đọc tưởng repo hoàn thành, và không thể chạy được lệnh được ghi là "chạy lệnh này".
- **Hệ quả**: Đã bổ sung bảng "Đính chính 2026-12-04" trong `docs/plan_remaining.md`, `docs/training.md`, `docs/models.md`.

### D-21: Gộp `origin/main` bằng `--allow-unrelated-histories`, giữ bản local cho code đã rà soát (2026-12-04)
- **Bối cảnh**: `main` local (26 commit) và `origin/main` (29 commit) có **lịch sử git tách rời hoàn toàn** — `git merge-base` trả về rỗng (không có commit cha chung). Nguyên nhân: lịch sử remote đã bị ghi lại (force-push) ở đâu đó trước đây. Không thể push thẳng (non-fast-forward), cũng không thể merge thông thường (`fatal: refusing to merge unrelated histories`).
- **Quyết định**:
  1. Tạo 2 nhánh backup trước khi merge: `backup/local-main-before-merge` (f66e301) + `backup/remote-main-snapshot` (1919462).
  2. `git merge origin/main --allow-unrelated-histories` → 55 file conflict.
  3. **Giữ bản local** cho toàn bộ 55 file conflict — vì chúng là code/docs đã được rà soát kỹ (config↔checkpoint parity D-18, mel canonical D-19).
  4. **Nhận 153 file mới** từ remote: scripts tối ưu Colab T4, `src/data/build_mel_cache.py`, `src/training/{tuner,variant_search,baseline,colab_perf}.py`, `src/data/audio_transforms.py`, `configs/tuning_space.yaml`, `docs/{colab_notebook,colab_t4,spec_tuning}.md`, `data/processed/demo/` (2,35 MB).
- **Rà soát lại sau merge** (bắt buộc — remote dùng thang 10 lớp + `n_fft=1024`):
  1. `src/data/build_mel_cache.py`: `n_fft=1024` (tối ưu tốc độ) → **lệch checkpoint** → sửa về `2048` + `hop_length=512` + `power_to_db(top_db=80)`.
  2. `src/models/architecture.py`: remote đã ghi đè, mất hỗ trợ `variant` → khôi phục `FACE_VARIANTS`/`AUDIO_VARIANTS`/`RAW_WAVEFORM_VARIANTS` + `build_face_model`/`build_audio_model`/`count_parameters`; mặc định giữ `resnet18_gray`/`cnn_mel_4blocks` để load được checkpoint 7 lớp.
  3. `src/data/audio_dataset.py`: khôi phục `mode='waveform'` (Wav2Vec2) + `_resolve_path` (manifest Windows → Colab Linux).
  4. `src/data/dataloaders.py`: thêm `mode`/`waveform_sec`/`persistent_workers`.
  5. `src/evaluation/metrics.py`: thêm `compute_metrics`/`format_report`/`confusion_to_text` (được `fusion_eval.py` + `scripts/eval_fusion.py` gọi).
  6. `src/evaluation/__main__.py`: thêm `load_model`/`plot_confusion`.
  7. `src/data/transforms.py`: dùng `class TrainFaceTransform` (picklable khi `num_workers > 0` trên Windows) thay closure.
  8. `configs/model_config.yaml`: thêm khoá `variant` cho 2 nhánh.
  9. `tests/unit/test_fusion_and_demo.py`: file từ remote viết cho thang 10 lớp + `n_fft=1024` → viết lại cho thang 7 lớp + mel 2048.
- **Lý do**: Push trực tiếp sẽ mất toàn bộ công việc local (26 commit); force-push sẽ mất 29 commit remote (gồm scripts tối ưu Colab T4 đã tốn công). Merge + giữ bản local cho phần đã rà soát là phương án ít rủi ro nhất.
- **Kiểm chứng**: `pytest tests/unit -q` → **82 passed, 3 skipped**; script AST quét toàn bộ `src/**/*.py` + `scripts/*.py` → **0 lỗi import**; 5 CLI chạy OK; cả 2 checkpoint load OK (`num_classes=7`); `build_model` dựng được 5 variant mặt + 2 variant tiếng.
- **Hệ quả**: Cập nhật `docs/progress_status.md` (module 21), `MODEL_WORKFLOW.md` (bảng cập nhật), `PROMPTING_LOG.md`/`.csv` (P-044). Claim "khối T chưa triển khai" ở D-20 được đính chính: **code đã có**, chỉ còn chạy train thật trên máy có GPU + dữ liệu.

---

## D-22 — Xoá 5 file model phụ, chốt 2 model duy nhất (2026-12-07)

- **Quyết định**: Xoá `src/models/face_cnn.py` (ResNet-50), `face_efficientnet.py`, `face_vit.py`, `audio_lstm.py`, `audio_wav2vec.py`. Gỡ tương ứng khỏi `FACE_VARIANTS` / `AUDIO_VARIANTS` trong `src/models/architecture.py` và khỏi `configs/tuning_space.yaml`. Sửa `TUNING_VARIANT` trong `notebooks/tune_face_colab.ipynb` (`resnet50_gray` → `resnet18_gray`).
- **Lý do**:
  1. **Nhất quán với D-14** — thiết kế cuối cùng chỉ có 2 model (ResNet-18 1 kênh + VGG-style 4 khối). Giữ 5 file model phụ + 6 biến thể trong tuning space khiến tài liệu mô tả sai so với code (đúng lỗi đã bị chỉ ra ở P-041).
  2. **Bug nghiêm trọng trong notebook tuning** — `tune_face_colab.ipynb` đặt `TUNING_VARIANT = "resnet50_gray"`. Chạy notebook đó sẽ train **ResNet-50** thay vì ResNet-18, tức là **train lại model khác hẳn model đã train** (11,17M tham số, kiến trúc khác, `state_dict` không load được) — mất trắng toàn bộ kết quả mặt.
  3. **Rủi ro OOM / chậm trên Colab T4** — `vit_small_gray` (22M tham số, ảnh 224×224) và `wav2vec2_base` (~94M tham số, waveform thô) rất nặng so với T4 16 GB.
  4. **Đề tài yêu cầu 5 siêu tham số**, không yêu cầu 5 kiến trúc. Không gian tìm kiếm 5⁵ = 3125 tổ hợp vẫn giữ nguyên.
- **Kiểm chứng**:
  - `python -m src.models` → OK: face ~11,17M, audio ~1,21M, fusion `[2, 7]`.
  - `build_model("face", variant="resnet50_gray")` → `ValueError` đúng như mong đợi.
  - Số tham số khớp **chính xác** checkpoint: face `11.173.831` (`20261202-055803`), audio `1.206.439` (`20261117-063812`).
  - `configs/tuning_space.yaml` parse OK: 1 variant mỗi nhánh, 5 siêu tham số × 5 giá trị.
  - Grep toàn repo: **0** tham chiếu còn sót tới 5 file/variant đã xoá.
- **Hệ quả**:
  - `RAW_WAVEFORM_VARIANTS` thành set rỗng (giữ lại để mở rộng sau) → `mode='waveform'` trong `audio_dataset.py` không còn được dùng, nhưng vẫn giữ nguyên.
  - Bước "so sánh variant" trong 2 notebook trở nên **vô nghĩa** (chỉ 1 variant) — vẫn chạy được nhưng chỉ xác nhận lại model hiện tại.
  - `src/training/variant_search.py` vẫn giữ nguyên (hợp đồng CLI), dùng `--only` để giới hạn.
  - Cập nhật: `docs/models.md`, `docs/training.md`, `docs/spec_tuning.md`, `docs/plan_remaining.md`, `docs/colab_notebook.md`, `docs/colab_t4.md`, `docs/progress_status.md`, `configs/{model_config,tuning_space}.yaml`, `scripts/*` (5 file tham chiếu variant cũ).

---

## D-23 — 6 lỗi chặn chạy trên Colab T4 (2026-12-08)

- **Bối cảnh**: Không chạy notebook trên máy local (CPU) — đẩy lên Google Colab T4 để chạy. Trước khi đẩy, em rà toàn bộ 2 notebook + module mà chúng gọi, phát hiện **6 lỗi chắc chắn làm notebook hỏng trên Colab**. Toàn bộ đã sửa và kiểm chứng tĩnh (không chạy train).

### Lỗi 1 — Notebook audio trỏ nhầm bộ dữ liệu 10 lớp
- **Triệu chứng**: `notebooks/tune_audio_colab.ipynb` dùng `data/splits/audio_wav_10k_*.csv` — bộ này có **10 lớp** (label 0–9), trong khi `configs/model_config.yaml` khai `num_classes: 7`. Ba mẫu/lớp `contempt/boredom/excited` sẽ bị lọc bỏ (~30% dữ liệu) hoặc gây `IndexError`.
- **Sửa**: Dùng `audio_wav_hq_{train,val,test}.csv` (7 lớp, 49.000 mẫu) — đúng bộ mà `src/data/build_mel_cache.py` mặc định và tài liệu `docs/colab_notebook.md` quy định.

### Lỗi 2 — Ô "Kiểm tra dữ liệu" có **dead code**
- **Triệu chứng**: Khối thống kê phân bố lớp nằm **sau** `raise SystemExit(_nl.join(_lines))` → không bao giờ chạy. Người dùng không bao giờ thấy phân bố nhãn.
- **Sửa**: Tách thành vòng lặp riêng **sau** khối kiểm tra thiếu file (áp dụng cho cả 2 notebook).

### Lỗi 3 — Ô eval dùng CLI không tồn tại
- **Triệu chứng**: Ô eval trong notebook gọi `python -m src.evaluation` với `--branch / --variant / --ckpt / --val-csv / --test-csv / --out` — CLI thật của `src/evaluation/__main__.py` **không có** các tham số này (chỉ có `--face-ckpt / --audio-ckpt / --face-val-csv / ...`). → `argparse` báo lỗi, eval hỏng.
- **Sửa**: Sinh tên tham số theo nhánh: `_CKPT_ARG = "--face-ckpt" if BRANCH == "face" else "--audio-ckpt"` (tương tự cho `--*-val-csv`, `--*-test-csv`).

### Lỗi 4 — Ô report gọi module không có CLI
- **Triệu chứng**: `python -m src.evaluation.visualize_html --run-dir ... --out ...` — `visualize_html.py` là **module thư viện thuần**, không có `argparse`/`__main__` → chạy sẽ không sinh `report.html`.
- **Sửa**: Dùng `python -m src.evaluation.visualize --run-dir ...` (có CLI thật, `--run-dir` bắt buộc).

### Lỗi 5 — Đường dẫn tuyệt đối Windows trong manifest
- **Triệu chứng**: Cả 2 manifest chứa path Windows tuyệt đối (`E:/DAKHDL/data/processed/...`). Trên Colab (Linux) các path này **không tồn tại**:
  - `FaceDataset.__getitem__` gọi thẳng `Image.open(row["filepath"])` → **crash ngay** khi train nhánh mặt.
  - `src/data/build_mel_cache.py::_compute_one` đọc thẳng `str(wav_path)` → **toàn bộ cache mel lỗi**.
- **Sửa**: Thêm hàm resolve dùng chung cho cả 3 chỗ — thử path gốc → thử lại tương đối từ marker `/data/` hoặc `data/` → thử `cwd/<tên file>`:
  - `src/data/face_dataset.py::_resolve_path`
  - `src/data/audio_dataset.py::_resolve_path` (đã có sẵn — dùng làm chuẩn)
  - `src/data/build_mel_cache.py::_resolve_wav_path`

### Lỗi 6 — `input_size` (48 vs 96) không được truyền cho `build_model`
- **Triệu chứng**: `configs/model_config.yaml` khai `face.input_size: 96` (khớp checkpoint `20261202-055803`), nhưng `src/training/tuner.py` và `src/training/baseline.py` — **2 module notebook dùng để train** — gọi `build_model(...)` **không truyền `input_size`** → dựng model với 48 → train ở 48×48, **lệch checkpoint đã train**. (`src/training/__main__.py` đã có fix này từ 2026-12-04, nhưng tuner/baseline chưa.)
- **Sửa**: Truyền `input_size=int(branch_cfg.get("input_size", 48))` trong `tuner.py`, `baseline.py`; bổ sung cho `src/evaluation/__main__.py::load_model` và `src/evaluation/fusion_eval.py`. `src/evaluation/data.py` đã xử lý đúng (đọc `cfg` trong checkpoint, fallback `model_config.yaml`).

### Nguồn sửa: `scripts/build_tuning_notebooks.py` (generator)
Cả 2 notebook **đều được sinh từ** `scripts/build_tuning_notebooks.py`. Sửa tay notebook mà không sửa generator → lần regenerate sau sẽ hỏng lại. Vì vậy **toàn bộ 6 lỗi đã sửa tại generator**, rồi regenerate lại 2 notebook (35 ô mỗi cái).

### Kiểm chứng
- `python -m compileall -q src scripts` → **exit 0**.
- `scripts/check_tuning_notebooks.py` (mới) → **cú pháp + CLI hợp lệ** cho cả 2 notebook, 0 lỗi.
- `scripts/verify_colab_fixes.py` (mới) → **19/19 PASS**: resolve path (3 chỗ khớp nhau), `input_size == 96` + forward `(2,7)`, `input_size` có trong 5 file, cả 2 manifest ≤ 6 nhãn, `--help` của 7 module khớp 100% tham số notebook dùng.
- Số tham số **không đổi** (input_size không ảnh hưởng `state_dict`): face `11.173.831`, audio `1.206.439` — vẫn load được checkpoint cũ.

### Hệ quả
- Bộ dữ liệu dùng trên Colab: `face_hq_*` (mặt) + `audio_wav_hq_*` (tiếng) — cả hai 7 lớp, khớp `num_classes: 7`.
- Thêm 3 script tiện ích: `scripts/check_tuning_notebooks.py`, `scripts/verify_colab_fixes.py`, `scripts/list_notebook_cells.py`.
- **Chưa chạy train/tuning** — `results/tuning/` vẫn rỗng. Anh đẩy notebook lên Colab T4 để chạy.

---

## D-24 — Grid search 4x4 + fallback cache mel (2026-12-08)

### Phần 1 — Tuning đổi từ random search sang grid search (4 HP x 4 gia tri)

- **Yêu cầu**: tuning dùng **4 siêu tham so x 4 gia tri**, moi cau hinh **15 epoch**; train final **60 epoch** (patience 15). Gia tri **co san, khong random**.
- **Quyet dinh**:
  - `configs/tuning_space.yaml` — viet lai: 4 HP x 4 gia tri moi (4^4 = **256 to hop**).
    - Mat: `learning_rate, weight_decay, dropout, label_smoothing` (bo `class_weight_power`).
    - Tieng: `learning_rate, weight_decay, dropout, spec_augment_prob` (bo `label_smoothing`).
    - Bo gia tri `learning_rate = 1e-2` (diverge voi Adam + batch nho tren T4) va `dropout = 0.5` (head da co Dropout 0.35/0.45 -> underfit).
  - `src/training/tuner.py` — them **`--search {grid,random}`** (mac dinh `grid`) + ham `build_grid_plan()` dung `itertools.product`: thu **HET** 256 to hop, **khong trung lap**, **deterministic** (chay lai ra cung tap hop). `--trials 0` = khong gioi han. `--epochs` mac dinh **15**.
  - `src/training/baseline.py` — `HP_KEYS` khop 4 HP moi.
  - `scripts/build_tuning_notebooks.py` — `TRIAL_EPOCHS = 15`, `FINAL_EPOCHS = 60`, `FINAL_PATIENCE = 15`, them bien `SEARCH`.
  - `src/models/fusion.py` **khong doi** — late fusion van la geometric voi `w_face` quet tren val.
- **Tieu chi chon**: van la **`val_f1_macro` cao nhat** (F1-macro vi du lieu mat can bang 7 lop). **Test set giu kin** toi buoc eval cuoi, dung 1 lan duy nhat.
- **Kiem chung**: `scripts/verify_grid_search.py` (moi) → **29/29 PASS** (256 to hop khac nhau, deterministic, CLI dung mac dinh). `pytest tests/unit` → **83 passed, 10 skipped**.

### Phan 2 — Fallback cache mel (sua loi "Baseline that bai (code 1)")

- **Trieu chung**: tren Colab, `python -m src.training.baseline --branch audio ...` that bai ngay. Nguyen nhan: `build_mel_cache` bi **ngat giua chung** (het thoi gian/OOM) → manifest `_mel.csv` **van duoc ghi** voi cot `mel_path` day du, nhung file `.npy` **chua tao xong**. `AudioDataset._load_mel` goi `np.load` → **`FileNotFoundError`** → **hong ca run train** (baseline/final/tuning deu fail).
- **Sua** (3 phan):
  1. `src/data/audio_dataset.py::_load_mel_npy_or_fallback` — nap `.npy`; neu **thieu / hong / rong** (`FileNotFoundError, OSError, ValueError, EOFError`) → **tu trich lai tu WAV goc** bang chuan mel canonical (`wav_sang_mel_128`). Chi canh bao **1 lan** cho ca dataset (`_warned_missing_npy`).
     - `_mel_from_wav_fallback` — tim WAV theo thu tu uu tien: cot `filepath` trong manifest → `rglob` trong `data/processed` (chi khi can).
  2. `src/data/build_mel_cache.py::build_cache` — manifest `_mel.csv` ghi them cot **`mel_ok`** (True/False) + canh bao ro so file `.npy` chua co.
  3. `scripts/build_tuning_notebooks.py::CELL_MEL_CACHE` — sau khi build, **dem va bao cao** so file `.npy` thieu/hong theo tung split; khong chan train.
- **Hien qua**:
  - Train **khong con bi chet** vi cache mel hong — chi cham hon ~60 lan o phan data.
  - Mel fallback **dung chuan canonical** (D-19) nen khong lech chat luong so voi cache.
- **Kiem chung**:
  - `tests/unit/test_mel_cache_fallback.py` (moi, 8 test) → **8/8 PASS**: cache hop le, `.npy` thieu, `.npy` hong, fallback khop cache, `mel_path` luon tuong doi POSIX, `mel_ok` duoc ghi.
  - `scripts/verify_colab_fixes.py` → **26/26 PASS** (them muc 6 kiem tra fallback + `--search`).
  - `scripts/check_tuning_notebooks.py` → **2/2 notebook san sang**.
  - `pytest tests/unit -q` → **83 passed, 10 skipped**.

### Phan 3 — Bai "download data.7z ve may" (lam thua)

- **Quyet dinh**: bo file `data.7z` ve may de kiem tra cau truc archive. Ly do lam thua: du lieu da nam trong `E:/DAKHDL/data/processed`, Drive chi la **ban nen** cua dung folder do; viec kiem tra khong them giia tri nao, ton ~40 phut va ~4 GB dia.
- **Hien qua**: `scripts/check_drive_archive.py` **da xoa**. `DRIVE_FILE_ID` van duoc giu trong `scripts/build_tuning_notebooks.py` de notebook tu tai tren Colab.

---

## D-25 — Tối ưu tốc độ nạp CNN trên Web (INT8/FP16 + `onnxruntime-web/wasm`) & Đóng gói deploy Vercel (2026-12-12)

- **Bối cảnh**: File `face_cnn_runs.onnx` gốc (FP32) nặng **42,61 MB**, `audio_cnn_runs.onnx` nặng **4,60 MB**, và import mặc định `onnxruntime-web` kéo theo bản WASM JSEP **29,5 MB** + JS **418 KB** — khiến lần nạp đầu trên trình duyệt/điện thoại chậm. Ngoài ra, `.gitignore` và `web/.gitignore` chặn toàn bộ `*.onnx` và `web/public/wasm/` nên khi kết nối GitHub với Vercel để test trên điện thoại sẽ bị thiếu model/WASM.
- **Quyết định**:
  1. **Nén trọng số ONNX không giảm độ chính xác** (`scripts/optimize_onnx_models.py`, pure Python + NumPy, idempotent, gọi tự động ở cuối `scripts/export_runs_to_onnx.py`):
     - `face_cnn_runs.onnx`: lượng tử hóa trọng số **INT8 đối xứng theo kênh** (`DequantizeLinear`, `axis=0`) → **42,61 MB → 10,69 MB** (nhẹ hơn **3,99x**).
     - `audio_cnn_runs.onnx`: nén trọng số **FP16** (`Cast`) → **4,60 MB → 2,31 MB** (nhẹ hơn **1,99x**).
  2. **Thu gọn runtime WASM & Preload/Cache**: chuyển toàn bộ import web sang `onnxruntime-web/wasm` (`ort-wasm-simd-threaded.wasm` **14,8 MB**, JS **77 KB**), thêm `<link rel="preload" as="fetch" crossorigin>` trong `web/index.html` và nâng Cache API lên `emotion-ai-onnx-cache-v2` (tự dọn cache `v1` cũ, bỏ `res.clone()`) trong `web/src/utils/onnxLoader.ts`.
  3. **Đồng bộ 7 lớp & đủ 14 mẫu Demo**: khôi phục `disgust` (*Ghê tởm*) trên Web UI (`web/src/types/emotion.ts`, `MODEL_TO_UI_INDEX = [0, 1, 2, 3, 4, 5, 6]` trong `runtimeModel.ts`), bổ sung `face_1_disgust.png` + `voice_1_disgust.wav` + `manifest.json`.
  4. **Đóng gói deploy Vercel tự động**: mở ngoại lệ `.gitignore` + `web/.gitignore` cho 2 file ONNX nén + MediaPipe models (`~17 MB`); thêm `web/scripts/copy-wasm.mjs` chạy ở hook `prebuild` trong `web/package.json` để Vercel tự copy WASM từ `node_modules` sang `public/wasm/`.
  5. **Dọn code thừa 14 file** (`src/`, `scripts/`, `web/src/`) không ảnh hưởng API/hành vi, và đồng bộ toàn bộ tài liệu theo chuẩn `ai-fusion-workflow`.
- **Lý do**:
  1. Giảm ~4x dung lượng model mặt và ~2x WASM/Audio giúp trình duyệt và điện thoại nạp CNN nhanh hơn rõ rệt mà giữ nguyên chất lượng dự đoán (FaceCNN INT8 khớp **6/6** nhãn top-1 mẫu demo; AudioCNN FP16 sai số xác suất `< 0,001`).
  2. Hai file ONNX sau nén chỉ còn ~13 MB (nhỏ hơn nhiều giới hạn 100 MB của GitHub), kết hợp `prebuild` copy WASM giúp Vercel tự build sạch từ GitHub mà không phải commit >100 MB file WASM vào repo.
  3. Đồng bộ đủ 7 lớp trên Web UI + 14 mẫu demo giúp giao diện, checkpoint và tiểu luận Word khớp nhau 1-1.
- **Kiểm chứng**:
  - `python scripts/check_pending_modules.py` → OK (36/36 file module).
  - `pytest tests/unit` (nhóm offline) → **51 passed, 3 skipped, 0 failed**.
  - `npx --prefix web tsc -p web/tsconfig.json --noEmit` → **0 lỗi**.
  - `npm --prefix web run build` (`prebuild` + `tsc -b && vite build`) → pass (**2,77s**).
  - Benchmark `onnxruntime-web/wasm`: FaceCNN INT8 (`10,69 MB`, 7 lớp, `~34,7 ms`), AudioCNN FP16 (`2,31 MB`, 7 lớp, `~46,3 ms`); Vite dev server trả **HTTP 200** đủ 5/5 endpoint ONNX/WASM.
- **Hệ quả**:
  - Cập nhật đồng bộ: `MODEL_WORKFLOW.md`, `PROMPTING_LOG.{md,csv}` (`P-045` → `P-051`), `docs/{progress_status,AI_Usage,CHANGELOG}.md`, `MỤC LỤC TIỂU LUẬN.docx`, và bộ slide 12 trang.
  - Đẩy đồng bộ lên cả 2 nhánh `them-chuc-nang-va-fix-loi` và `main` để kết nối Vercel (`Root Directory: web`).

---

## D-26 — Sắp xếp lại cấu trúc repo & đồng bộ toàn bộ docs/audit log (2026-12-12)

- **Bối cảnh**: Sau ~35 commit và nhiều đợt merge, gốc repo còn nhiều file nằm sai chỗ (`download_mead.py`, `đề.txt`, `haarcascade_frontalface_default.xml`, `run_realtime.sh`), `scripts/` phình lên **58 file** trong đó phần lớn là script dùng-một-lần đã xong nhiệm vụ, còn tồn tại 2 file chết (`src/models/audio_cnn.py` trùng `AudioCNN`, `src/data/add_face_extra.py` đã bỏ từ D-13) và 1 file rỗng (`docs/re.md`). `docs/progress_status.md` có **2 lỗi vỡ bảng Markdown** (dòng Module Log 13–14 bị gộp, dòng Decisions Log bị chèn vào giữa Active Module) cùng nhiều dòng bị mất ký tự đầu do escape `\r` khi ghi file. `docs/eda.md` + `docs/visualization.md` khẳng định sai rằng script EDA "không còn trong repo" (thực tế vẫn còn ở `notebooks/`).
- **Quyết định**:
  1. **Tách `scripts/oneoff/`** — chuyển **28 script dùng-một-lần** (phân tích khả thi, MILP/CP-SAT cân bằng split, audit dữ liệu HQ, vẽ EDA `viz_*.py`) + `download_mead.py` vào `scripts/oneoff/`, kèm `README.md` phân nhóm công dụng. `scripts/` chỉ còn **entrypoint còn dùng được**.
  2. **Gom asset demo**: `haarcascade_frontalface_default.xml` (963 KB) → `src/demo/assets/`; cập nhật **2 chỗ dò đường dẫn** (`realtime_app.py`, `emotion_predictor.py`) theo thứ tự ưu tiên mới, giữ fallback vị trí cũ + `cv2.data.haarcascades` để không phá máy đã cấu hình.
  3. **Đưa shell script vào `scripts/`**: `run_realtime.sh` → `scripts/run_realtime.sh` (sửa `cd "$(dirname "$0")/.."` + đường dẫn `.venv` cho đúng gốc repo mới).
  4. **Tài liệu hoá đề bài**: `đề.txt` → `docs/de-bai-mon-hoc.md`, thêm bảng đối chiếu từng yêu cầu của đề với sản phẩm hiện tại.
  5. **Xoá file chết/rỗng**: `docs/re.md` (0 byte), `src/models/audio_cnn.py` (bản trùng `AudioCNN`, không file nào import), `src/data/add_face_extra.py` (chết từ D-13 nhưng vẫn còn file).
  6. **Sửa lỗi định dạng docs**: 2 bảng vỡ trong `progress_status.md`, các dòng bị mất ký tự đầu (`eport.html`, `esult.json`, `ariant\)`), chuẩn hoá lại các dòng Module Log 18–23 về tiếng Việt có dấu.
  7. **Đính chính `docs/eda.md` + `docs/visualization.md`**: nêu đúng script EDA vẫn còn ở `notebooks/`, và bộ vẽ lại từ dữ liệu HQ nằm ở `scripts/oneoff/viz_*.py`.
  9. **Xoá cặp smoke test dùng-một-lần**: `scripts/smoke_test.sh` + `scripts/make_synthetic_data.py` (chỉ phục vụ lẫn nhau, đã có `pytest` + `check_pending_modules.py` thay thế) và chuyển `check_balance.py`/`check_splits.py` (trỏ cứng bộ HQ cũ) vào `scripts/oneoff/`.
  10. **Đồng bộ audit**: cập nhật `README.md` (cây thư mục + lệnh chạy), `docs/README.md` (mục lục đủ 23 file, thêm nhóm Colab + đề bài), `MODEL_WORKFLOW.md` (mục 9 mới), `PROMPTING_LOG.md` + `PROMPTING_LOG.csv` (`P-052` → `P-053`).
- **Lý do**:
  1. Người mới đọc repo không phân biệt được đâu là entrypoint thật, đâu là script lịch sử → để chung một thư mục gây nhiễu và dễ chạy sai.
  2. `scripts/oneoff/` vẫn giữ file (không xoá) để tái lập được mọi số liệu đã báo cáo trong Word/Slide — yêu cầu minh bạch học thuật.
  3. File gốc repo chỉ nên là thứ thuộc về "bộ khung" project (`README`, `requirements`, `.gitignore`, 3 file audit) — mọi thứ khác phải nằm trong thư mục chức năng.
  4. Bảng Markdown vỡ làm số liệu hiển thị sai trên GitHub → docs sai là bug (nguyên tắc 8 của `ai-fusion-workflow`).
- **Loại bỏ**: Xoá hẳn 28 script one-off (mất khả năng tái lập); để nguyên tất cả ở `scripts/` (repo rối); giữ `audio_cnn.py` (trùng lặp gây nhầm model thật nằm ở `architectures.py`).
- **Kiểm chứng**:
  - `python scripts/check_pending_modules.py` → **OK (36/36 file module)**, 0 vi phạm.
  - `python -m pytest tests/unit -q` → **102 passed, 3 skipped, 0 failed** (baseline trước khi dọn cũng 102 passed → không hồi quy).
  - `rg` toàn repo: **0 tham chiếu gãy** tới các đường dẫn đã di chuyển; 0 dòng bảng vỡ (`^\|\|`).
  - Cây gốc repo còn đúng 6 file: `.gitignore`, `README.md`, `requirements.txt`, `MODEL_WORKFLOW.md`, `PROMPTING_LOG.md`, `PROMPTING_LOG.csv`.
- **Hệ quả**:
  - Cập nhật đồng bộ: `README.md`, `docs/README.md`, `docs/progress_status.md` (module 25 + quyết định này), `docs/CHANGELOG.md`, `docs/eda.md`, `docs/visualization.md`, `docs/demo.md`, `MODEL_WORKFLOW.md`, `PROMPTING_LOG.{md,csv}`, `scripts/oneoff/README.md` (mới), `docs/de-bai-mon-hoc.md` (mới).
  - Ai muốn chạy lại EDA: `python scripts/oneoff/viz_plots.py` → `python scripts/oneoff/viz_report.py` (chạy từ gốc repo, cần `data/splits/{face_hq,audio_wav_hq}_*.csv`).
  - Ai muốn chạy app realtime: `bash scripts/run_realtime.sh` (đường dẫn mới, đường dẫn cũ ở gốc không còn).

