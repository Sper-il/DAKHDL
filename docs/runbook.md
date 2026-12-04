# Runbook — Sổ vận hành End-to-End Emotion Fusion

> Mọi lệnh chạy theo đúng thứ tự: setup → split → sanity → train → eval → visualize → demo. Mỗi lệnh đều ghi rõ input, output và cách kiểm tra.

## 0. Quy ước đường dẫn
- Dữ liệu gốc: `data/raw/fer2013.csv`, `data/raw/audio/*.wav` (RAVDESS 1.440 file) + `data/raw/crema/AudioWAV/*.wav` (CREMA-D 7.442 file) + `data/raw/asvp/{Audio,Bonus}/actor_*/*.wav` (ASVP-ESD bản Kaggle, giữ 12.227 file thuộc 6/13 mã khớp thang 7 lớp).
- Split: `data/splits/face_*.csv` (7 lớp) + `data/splits/audio_*.csv` (7 lớp, cột `filepath,speaker,label,source`).
- Mel cache: `data/processed/audio/{train,val,test}/*.npy` + `data/splits/audio_*_proc.csv`.
- Checkpoint: `results/runs/<ts>/best.pt` (cả 2 nhánh đều 7 lớp).
- Kết quả eval: `results/runs/<ts>/metrics.json` · Báo cáo: `results/runs/<ts>/report.html` · Demo: `results/demo/<ts>/`.

> ⚠️ **`data/` bị gitignore** — clone mới sẽ **không có** dữ liệu. Phần train nhánh tiếng cần máy có GPU + đủ 3 corpus (RAVDESS + CREMA-D + ASVP-ESD). Trên máy chỉ có dataset gốc cho nhánh mặt thì chỉ chạy được các bước liên quan tới mặt + eval/demo dùng checkpoint có sẵn.
>
> ⚠️ **Mel-spectrogram phải theo chuẩn librosa** (min -80 dB, `power_to_db(ref=max, top_db=80)`). Mọi đường sinh mel trong repo đều gọi chung `src/data/mel.py::wav_sang_mel_128()` — **không** gọi `librosa`/`torchaudio` trực tiếp (lệch chuẩn → model hỏng âm thầm). Test chống tái phát: `pytest tests/unit/test_mel_standard.py`. Xem `docs/data.md` mục 4b.

## 1. Split dữ liệu (chạy 1 lần)
```bash
# Tùy chọn: tải CREMA-D + ASVP-ESD trước để gộp vào nhánh tiếng
python -m src.data.download_cremad
python -m src.data.download_asvp
python -m src.data.make_splits

# Bộ cân bằng 10k (nguồn của checkpoint nhánh mặt)
python scripts/prepare_data10k.py --root <data_root>
```
- **Kiểm tra**: đủ 6 file split. Mặt cân bằng 49.000 train / 10.500 val / 10.500 test (1.500/lớp ở val & test); tiếng gộp 3 nguồn 21.109 mẫu (train 14.457 / val 3.200 / test 3.452, 246 speaker), split theo speaker seed 42.
- **Verify loader**:
```bash
python -m src.data --config configs/data_config.yaml \
  --face-csv data/splits/face_val.csv \
  --audio-csv data/splits/audio_val.csv
```
- **Đạt**: batch mặt `[4,1,48,48]`, batch tiếng `[4,1,128,128]`.

## 2. Sanity check (2 epoch, bắt buộc trước train full)
```bash
python -m src.training --branch face \
  --train-csv data/splits/face_train.csv \
  --val-csv data/splits/face_val.csv --sanity

python -m src.training --branch audio \
  --train-csv data/splits/audio_train.csv \
  --val-csv data/splits/audio_val.csv --sanity
```
- **Đạt**: loss giảm, sinh `results/runs/<ts>/config.yaml` và `models/checkpoints/<branch>/best.pt`.
- **⚠️** `--sanity` ghi đè `best.pt` — sau đó phải train thật lại.

## 3. Train full
### 3a. CLI giàu log (đã dùng để tạo checkpoint thực tế)
```bash
python -m src.training.train_cli --config configs/face.yaml  --set data_root=<data_root>
python -m src.training.train_cli --config configs/audio.yaml --set data_root=<data_root>
```
- **Theo dõi**: log epoch (train loss, val loss/acc/F1), TensorBoard trong `results/runs/<ts>/tb/`, early stopping theo `val_macro_f1`.
- **Output**: `best.pt`, `best.state.pt`, `last.pt` trong `results/runs/<ts>/`.

### 3b. CLI chuẩn skill
```bash
python -m src.training --branch face \
  --train-csv data/splits/face_train.csv \
  --val-csv data/splits/face_val.csv

python -m src.training --branch audio \
  --train-csv data/splits/audio_train.csv \
  --val-csv data/splits/audio_val.csv
```
- **Output**: `best.pt`, `best.state.pt`, `last.pt` trong `models/checkpoints/<branch>/`.

## 4. Đánh giá
> Module `src/evaluation/` đã có code đầy đủ (EVAL + VISUALIZE).
```bash
python -m src.evaluation \
  --face-ckpt results/runs/20261202-055803/best.pt \
  --face-test-csv data/splits/face_test.csv \
  --audio-ckpt results/runs/20261117-063812/best.pt \
  --audio-test-csv data/splits/audio_test_proc.csv \
  --run-dir results/runs/<ts>
```
- **Output**: `results/runs/<ts>/metrics.json` (kết quả val/test, từng lớp, theo nguồn dữ liệu, latency).
- **Kiểm tra**: đọc `metrics.json`, đối chiếu ngưỡng trong `configs/eval_config.yaml`.
- **⚠️** Nếu không truyền `--face-test-csv` / `--audio-test-csv`, CLI tự dò trong `data/splits/`; không tìm thấy sẽ báo `FileNotFoundError`.

## 5. Visualize (sinh PNG + report.html offline)
```bash
python -m src.evaluation.visualize --run-dir results/runs/<ts>
```
- **Output**: `results/runs/<ts>/plots/*.png` (8 ảnh) + `results/runs/<ts>/report.html` (~256 KB, offline 100%).
- **Kiểm tra**: mở `report.html` bằng double-click, không cần mạng.

## 6. Demo 1 lệnh
```bash
python -m src.demo \
  --image data/processed/demo/face_01_label0.png \
  --audio data/processed/demo/voice_01_label6.wav \
  --face-ckpt results/runs/20261202-055803/best.pt \
  --audio-ckpt results/runs/20261117-063812/best.pt
```
- **Output**: `results/demo/<ts>/result.json` + `index.html`.
- **Đạt**: JSON đủ `{emotion, confidence, probs_fused[7], inference_time_ms}`, `probs_fused` tổng = 1.

## 7. Test hồi quy
```bash
pytest tests/unit -q
python scripts/check_pending_modules.py
```
- **Đạt**: toàn bộ test pass (39 passed, 3 skipped), `check_pending_modules.py` exit 0.

## 8. Web client realtime (tuỳ chọn)
```bash
cd web
npm install
npm run setup   # export ONNX + tải assets MediaPipe
npm run dev     # http://localhost:5173
```
- **Kiểm tra**: mở trình duyệt, cấp quyền camera + micro, thấy phân bố 7 lớp cảm xúc cập nhật realtime.

## 9. Khi train fail xem ở đâu
- Log train: console + `results/runs/<ts>/config.yaml` + `train.log` + TensorBoard `results/runs/<ts>/tb/`.
- Log eval: `results/runs/<ts>/metrics.json`.
- Lỗi data shape: chạy lại bước 1, đối chiếu `docs/data.md` và `docs/data-flow.md`.
- Lỗi model shape: đối chiếu `docs/models.md` (face `[B,1,48,48]` → nội suy 96×96, audio `[B,1,128,128]`, output cả 2 `[B,7]`, fusion `[B,7]`).
