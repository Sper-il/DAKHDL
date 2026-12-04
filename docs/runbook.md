# Runbook — Sổ vận hành End-to-End Emotion Fusion

> Mọi lệnh chạy theo đúng thứ tự: setup → split → sanity → train → eval → visualize → demo. Mỗi lệnh đều ghi rõ input, output và cách kiểm tra.

## 0. Quy ước đường dẫn
- Dữ liệu gốc: `data/raw/fer2013.csv`, `data/raw/audio/*.wav` (RAVDESS 1.440 file) + `data/raw/crema/AudioWAV/*.wav` (CREMA-D 7.442 file) + `data/raw/asvp/{Audio,Bonus}/actor_*/*.wav` (ASVP-ESD bản Kaggle 13.964 WAV, giữ 12.227 file thuộc 6/13 mã khớp thang 7 lớp).
- Split: `data/splits/face_*.csv` (7 lớp, cột `label,pixels,Usage`), `data/splits/audio_*.csv` (7 lớp, cột `filepath,speaker,label,source`).
- Checkpoint: `models/checkpoints/<face|audio>/best.pt` (face `[7]`, audio `[7]`).
- Kết quả: `results/runs/<ts>/`, demo: `results/demo/<ts>/`.

## 1. Split dữ liệu (chạy 1 lần)
```bash
# Tùy chọn: tải CREMA-D + ASVP-ESD trước để gộp vào nhánh tiếng
python -m src.data.download_cremad
python -m src.data.download_asvp
python -m src.data.make_splits
```
- **Kiểm tra**: đủ 6 file split, mặt tổng 35.887 mẫu (train 28.709 / val 3.589 / test 3.589), tiếng gộp 3 nguồn tổng 21.109 mẫu (train 14.457 / val 3.200 / test 3.452, 246 speaker), split theo speaker seed 42.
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
```bash
python -m src.training --branch face \
  --train-csv data/splits/face_train.csv \
  --val-csv data/splits/face_val.csv

python -m src.training --branch audio \
  --train-csv data/splits/audio_train.csv \
  --val-csv data/splits/audio_val.csv
```
- **Theo dõi**: log epoch (train loss, val loss/acc/F1), TensorBoard trong `run_dir/tb/`, early stopping `patience=7` theo `val_f1_macro`.
- **Output**: `best.pt`, `best.state.pt`, `last.pt` trong `models/checkpoints/<branch>/`.

## 4. Đánh giá
> Module `src/evaluation/` đã có code. Riêng phần VISUALIZE (sinh `report.html`) chưa làm — xem `docs/visualization.md`.
```bash
python -m src.evaluation \
  --face-ckpt models/checkpoints/face/best.pt \
  --face-test-csv data/splits/face_test.csv \
  --audio-ckpt models/checkpoints/audio/best.pt \
  --audio-test-csv data/splits/audio_test.csv \
  --run-dir results/runs/<ts>
```
- **Output**: `results/runs/<ts>/results.json` (kết quả val/test, từng lớp, theo nguồn dữ liệu).
- **Kiểm tra**: đọc `results.json`, đối chiếu ngưỡng trong `configs/eval_config.yaml`.

## 5. Demo 1 lệnh
> Module `src/demo/` chưa triển khai. Xem `docs/demo.md`.
```bash
python -m src.demo \
  --image data/processed/demo/face_01.png \
  --audio data/processed/demo/voice_01.wav \
  --face-ckpt models/checkpoints/face/best.pt \
  --audio-ckpt models/checkpoints/audio/best.pt
```
- **Output**: `results/demo/<ts>/result.json` + `index.html`.
- **Đạt**: JSON đủ `{emotion, confidence, probs_fused[7], inference_time_ms}`, latency ≤ 200 ms trên GPU.

## 6. Test hồi quy
```bash
pytest tests/unit -q
python scripts/check_pending_modules.py
```
- **Đạt**: toàn bộ test pass, `check_pending_modules.py` exit 0.

## 7. Web client realtime (tuỳ chọn)
```bash
cd web
npm install
npm run setup   # export ONNX + tải assets MediaPipe
npm run dev     # http://localhost:5173
```
- **Kiểm tra**: mở trình duyệt, cấp quyền camera + micro, thấy phân bố 7 lớp cảm xúc cập nhật realtime.

## 8. Khi train fail xem ở đâu
- Log train: console + `results/runs/<ts>/config.yaml` + TensorBoard + `results/runs/<ts>/train.log`.
- Log eval: `results/runs/<ts>/results.json`.
- Lỗi data shape: chạy lại bước 1, đối chiếu `docs/data.md` và `docs/data-flow.md`.
- Lỗi model shape: đối chiếu `docs/models.md` (face `[B,1,48,48]`, audio `[B,1,128,128]`, output cả 2 `[B,7]`, fusion `[B,7]`).
