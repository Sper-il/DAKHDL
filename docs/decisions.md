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
