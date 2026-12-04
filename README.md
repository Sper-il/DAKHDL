# Nhận diện cảm xúc từ khuôn mặt + giọng nói (Emotion Fusion)

> Nhận diện cảm xúc từ ảnh khuôn mặt và giọng nói bằng Deep Learning với fusion muộn; kèm web client realtime chạy hoàn toàn trong trình duyệt bằng ONNX Runtime Web.

## 1. Project Overview
Dự án nghiên cứu và xây dựng hệ thống nhận diện cảm xúc đa mô hình cho đồ án môn học. Hệ thống gồm hai nhánh độc lập:

- **Nhánh mặt** — ResNet-18 trên ảnh xám 48×48, nguồn FER2013 + ảnh bổ sung cho 3 lớp cảm xúc mới.
- **Nhánh tiếng** — CNN 4 khối trên Mel-spectrogram 128×128, nguồn RAVDESS + CREMA-D + ASVP-ESD.
- **Late fusion** — gộp xác suất hai nhánh (trung bình số học hoặc trung bình nhân), trọng số chọn trên tập validation.

Đối tượng dùng là sinh viên và giảng viên: chạy trên GPU lab, xem kết quả qua `report.html` mở bằng double-click, demo bằng một lệnh duy nhất. Mọi quyết định Define và Design được chốt trong `docs/progress_status.md`.

> 📋 **Trạng thái hiện tại:** DATA ✅ · MODELS ✅ · TRAINING ✅ · EVALUATION ✅ · VISUALIZE ⏳ · DEMO ⏳ · WEB CLIENT ✅
> Kế hoạch công việc còn lại: **`docs/plan_remaining.md`**.

## 2. Problem Statement
Nhận diện cảm xúc từ khuôn mặt và giọng nói trên **thang 10 lớp**: 7 lớp cơ bản (angry, disgust, fear, happy, sad, surprise, neutral) cộng 3 lớp mới (contempt, boredom, excited). Bài toán khó vì FER2013 mất cân bằng lớp, ảnh nhỏ 48×48, âm thanh nhiễu nền và khác speaker, 3 lớp mới rất ít mẫu.

**Kết quả đạt được (checkpoint 7 lớp, `results/runs/`):**

| Nhánh | Test Accuracy | Test Macro-F1 | Ghi chú |
|---|---|---|---|
| Face (ResNet-18) | **71,21 %** | **71,40 %** | val 10.500 mẫu, test 10.500 mẫu, best epoch 19 |
| Audio (CNN 4 khối) | **64,80 %** | **64,11 %** | test 3.151 mẫu; theo nguồn: ASVP 70,57 % · CREMA-D 59,26 % · RAVDESS 57,50 % |
| Fusion (late) | xem `results/runs/20261204-0100/fusion_results.json` | — | trọng số chọn trên val |

> ⚠️ Checkpoint hiện tại là **7 lớp**, khác với thiết kế 10 lớp trong docs. Bước tiếp theo là train lại 2 nhánh trên thang 10 lớp.

## 3. Main Features
| Độ ưu tiên | Tính năng | Lý do |
|------------|-----------|-------|
| Must | Data pipeline mặt (48×48) + tiếng (mel 128×128), split seed 42, không leakage speaker | Không có dữ liệu sạch thì mọi model đều sai |
| Must | Face-CNN + Audio-CNN + late fusion | Yêu cầu cốt lõi của đề tài đa mô hình |
| Must | Eval 2 lớp (model + pipeline) — `python -m src.evaluation` | Chứng minh metric và cho giảng viên chấm không cần mạng |
| Must | Web client realtime (camera + micro) chạy 100% trong trình duyệt | Trình diễn trực tiếp, không cần server |
| Should | Confusion matrix per-class + phân tích theo nguồn dữ liệu | Phân tích lỗi trung thực, tăng điểm báo cáo |
| Should | Log chi tiết từng tensor tham số (`params.csv`) | Thấy rõ tham số nào đứng yên, tham số nào bất ổn |
| Could | `report.html` offline (bước VISUALIZE) | Báo cáo 1 file, mở double-click |
| Could | Demo 1 lệnh `python -m src.demo` (bước DEMO) | Tiêu chí chạy được end-to-end |

Out of scope MVP: nhiều người cùng lúc, video dài, 4 nhãn ASVP còn lại (pleasure/pain/disappointment/breath), mobile/edge yếu.

## 4. System Architecture
```
[Ảnh mặt 48×48 xám] ──► [FaceCNN: ResNet-18] ──► p_mặt[7] ─┐
                                                           ├─► [Late Fusion] ──► emotion + confidence
[WAV 16 kHz] ──► [Mel 128×128] ──► [AudioCNN: 4 khối] ──► p_tiếng[7] ─┘
```
Chi tiết xem `docs/architecture.md`, luồng dữ liệu xem `docs/data-flow.md`, API từng module xem `docs/api.md`.

## 5. Folder Structure
```
DAKHDL/
├── data/                  # dữ liệu (gitignore) — raw / processed / splits
├── src/                   # source code Python
│   ├── data/              # load, augment, split (mặt + tiếng)
│   ├── models/            # FaceCNN, AudioCNN, fusion
│   ├── training/          # vòng train + log
│   ├── evaluation/        # metrics + CLI + visualize (⏳ visualize chưa làm)
│   └── demo/              # demo 1 lệnh (⏳ chưa làm)
├── configs/               # data_config / model_config / train_config / eval_config + face.yaml / audio.yaml
├── results/
│   ├── runs/<timestamp>/  # metrics.json, config.yaml, logs.txt, plots/, report.html
│   └── eda/               # biểu đồ EDA
├── notebooks/             # EDA, train_colab.ipynb
├── scripts/               # check_data, export_runs_to_onnx, plot_logs, check_pending_modules...
├── tests/unit/            # unit test
├── docs/                  # 19 file tài liệu (architecture, api, data-flow, evaluation...)
├── web/                   # web client React + Vite + ONNX Runtime Web
├── .cursor/skills/        # skill ai-fusion-workflow (chuẩn làm việc của repo)
├── README.md
└── requirements.txt
```

## 6. Installation / Run / Test
```bash
# 1. Clone
git clone <url> && cd DAKHDL

# 2. Virtual env
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# 3. Cài dependency
pip install -r requirements.txt

# 4. Chuẩn bị data — xem docs/data.md, đặt vào data/raw/
python scripts/check_data.py --data-root <data_root>

# 5. Train (2 nhánh)
python train.py --config configs/face.yaml  --set data_root=<data_root>
python train.py --config configs/audio.yaml --set data_root=<data_root>

# 6. Evaluate (model + fusion) → results/runs/<ts>/metrics.json
python -m src.evaluation --face-ckpt <ckpt> --audio-ckpt <ckpt> --data-root <data_root>

# 7. Test
python -m pytest tests/unit -q
python scripts/check_pending_modules.py
```

### Web client realtime
```bash
cd web
npm install
npm run setup     # export ONNX + tải assets MediaPipe
npm run dev       # http://localhost:5173
```
> Trên Windows nếu `npm` không được nhận diện: thêm `$env:LOCALAPPDATA\Programs\nodejs` vào `$env:PATH`.

### Ghi đè cấu hình
Mọi tham số trong `configs/*.yaml` ghi đè được bằng `--set`:
```bash
python train.py --config configs/face.yaml --set num_classes=10 train.lr=0.0005 model.input_size=96
```
Tiếp tục run bị ngắt: `python train.py --config configs/face.yaml --run-dir results/runs/<tên> --resume`

## 7. Example Input → Output
**Input**
```json
{
  "image_path": "data/processed/demo/face_01_label0.png",
  "audio_path": "data/processed/demo/voice_01_label6.wav",
  "face_ckpt": "results/runs/20261202-055803/best.pt",
  "audio_ckpt": "results/runs/20261117-063812/best.pt"
}
```
**Output**
```json
{
  "emotion": "Giận dữ",
  "confidence": 0.74,
  "probs_face": [0.41, 0.08, 0.11, 0.19, 0.07, 0.06, 0.08],
  "probs_audio": [0.52, 0.05, 0.09, 0.12, 0.08, 0.05, 0.09],
  "probs_fused": [0.47, 0.06, 0.10, 0.15, 0.08, 0.06, 0.08],
  "inference_time_ms": 23
}
```
> Giá trị trên là **ví dụ minh hoạ theo định dạng**, không phải output của một run cụ thể. Định dạng thật ghi trong `docs/api.md`.

## 8. Results
Lần chạy mới nhất nằm ở `results/runs/<timestamp>/` — mỗi run có `results.json` (kết quả cuối), `epochs.csv`, `per_class.csv`, `confusion_{val,test}.png`.

| Metric | Target | Đạt được | Run |
|--------|--------|----------|-----|
| Face accuracy (7 lớp) | ≥ 0,65 | **0,7121** | `20261202-055803` |
| Face macro-F1 (7 lớp) | ≥ 0,60 | **0,7140** | `20261202-055803` |
| Audio accuracy (7 lớp) | ≥ 0,60 | **0,6480** | `20261117-063812` |
| Audio macro-F1 (7 lớp) | ≥ 0,60 | **0,6411** | `20261117-063812` |
| Fusion accuracy | ≥ 0,70 | xem `20261204-0100/fusion_results.json` | `20261204-0100` |
| Latency end-to-end | ≤ 200 ms | chưa đo trên pipeline đầy đủ | — |
| `report.html` | < 10 MB, offline | ⏳ bước VISUALIZE chưa làm | — |

## 9. Limitations
- **Checkpoint là 7 lớp, thiết kế là 10 lớp** — cần train lại trước khi nộp.
- **Fusion đánh giá bằng cặp ghép giả lập**: ảnh mặt và âm thanh đến từ các bộ dữ liệu độc lập, không cùng một người. Lợi ích fusion có thể **cao hơn** so với dữ liệu ghép cặp thật. Cần data audio-video cùng clip để kết luận chắc hơn.
- **Lớp `excited` ở nhánh mặt là proxy từ `happy` (AffectNet)**, không phải ground truth thật.
- **3 lớp mới rất ít mẫu** (mặt boredom 358, excited 600; tiếng excited 401) → F1 từng lớp mới thấp hơn trung bình.
- **Nguồn dữ liệu có thể bị model học** (nhãn 7–9 chỉ có ở ASVP) → đã tách kết quả theo nguồn để đối chiếu.
- Chưa có `report.html` và demo 1 lệnh; chưa đo latency end-to-end trên đúng phần cứng mục tiêu.

## 10. Future Improvements
- Train lại 2 nhánh trên **thang 10 lớp** và chạy hyperparameter tuning (160 trial/nhánh, random search seed 42) — xem `docs/plan_remaining.md`.
- Viết `src/evaluation/visualize.py` + `visualize_html.py` sinh `report.html` offline 1 file từ `metrics.json`.
- Viết `src/demo/__main__.py` — demo 1 lệnh, đo latency live, xuất `results/demo/<ts>/index.html`.
- Ablation: ảnh extra có làm giảm accuracy 7 lớp FER2013 gốc không.
- Thu thập ảnh `excited` thật thay cho proxy `happy`.

---

Được duy trì với skill **ai-fusion-workflow** (`.cursor/skills/ai-fusion-workflow/`).
Xem `docs/AI_Usage.md` để biết cách AI được sử dụng trong project và `docs/progress_status.md` để biết trạng thái chi tiết.
