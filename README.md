# Nhận diện cảm xúc từ khuôn mặt + giọng nói (Emotion Fusion)

> Nhận diện cảm xúc từ ảnh khuôn mặt và giọng nói bằng Deep Learning với fusion muộn; kèm web client realtime chạy hoàn toàn trong trình duyệt bằng ONNX Runtime Web.

## 1. Project Overview
Dự án nghiên cứu và xây dựng hệ thống nhận diện cảm xúc đa mô hình cho đồ án môn học. Hệ thống gồm **2 nhánh độc lập, mỗi nhánh đúng 1 model**:

- **Nhánh mặt** — FaceCNN = **ResNet-18 1 kênh** trên ảnh xám 48×48 (nội suy 96×96), tập cân bằng 10k.
- **Nhánh tiếng** — AudioCNN = **CNN VGG-style 4 khối** trên Mel-spectrogram 128×128, nguồn RAVDESS + CREMA-D + ASVP-ESD (21.109 mẫu).
- **Late fusion** — gộp xác suất hai nhánh bằng **trung bình nhân `geometric`** (`configs/model_config.yaml` → `fusion.method: geometric`), trọng số `w_face=0.5` chọn trên tập validation.

> ⚠️ Hệ thống **chỉ dùng 2 model** (ResNet-18 + VGG4). Không có model phụ, không có nhánh đa đầu (`part_head`, `tone_head`) — đã loại khỏi thiết kế cuối cùng.

Đối tượng dùng là sinh viên và giảng viên: chạy trên GPU lab, xem kết quả qua `report.html` mở bằng double-click, demo bằng một lệnh duy nhất. Mọi quyết định Define và Design được chốt trong `docs/progress_status.md`.

> 📋 **Trạng thái hiện tại:** DATA ✅ · MODELS ✅ · TRAINING ✅ · EVALUATION ✅ · VISUALIZE ✅ · DEMO ✅ · WEB CLIENT ✅ · TUNING ⏳ (code đã có, chưa chạy train thật)
> Kế hoạch công việc còn lại: **`docs/plan_remaining.md`**.

## 2. Problem Statement
Nhận diện cảm xúc từ khuôn mặt và giọng nói trên **thang 7 lớp cơ bản**: angry, disgust, fear, happy, sad, surprise, neutral. Bài toán khó vì FER2013 mất cân bằng lớp (disgust chỉ 1,5% train), ảnh nhỏ 48×48, âm thanh nhiễu nền và khác speaker.

**Kết quả đạt được (checkpoint 7 lớp, `results/runs/`):**

| Nhánh | Model | Test Accuracy | Test Macro-F1 | Nguồn |
|---|---|---|---|---|
| Face | ResNet-18 1 kênh (96×96) | **71,21 %** | **71,40 %** | đánh giá độc lập (`20261202-055803`) |
| Audio | CNN VGG4 4 khối (128×128) | **64,80 %** | **64,11 %** | đánh giá độc lập (`20261117-063812`) |
| Fusion (late, geometric, w=0,5) | — | **82,92 %** ± 0,47 | **82,58 %** ± 0,46 | tập ghép cặp 20 seeds (`20261204-0100`) |

> Trên tập ghép cặp (cùng điều kiện đánh giá fusion): chỉ mặt 71,74 % · chỉ tiếng 64,80 % → fusion **hơn +11,18 điểm** so với nhánh đơn tốt nhất.
>
> ✅ Thiết kế, dữ liệu, checkpoint và web client đều dùng chung **thang 7 lớp** và **đúng 2 model**.
> ⚠️ Fusion được đánh giá bằng **cặp ghép giả lập** (ảnh mặt và âm thanh từ 2 bộ dữ liệu độc lập, không cùng một người) — lợi ích fusion có thể cao hơn thực tế. Xem `docs/evaluation.md`.
> ⚠️ Nhánh tiếng **chưa đạt** ngưỡng 0,70 của `configs/eval_config.yaml` (thiếu 5,2 điểm). Đã chẩn đoán 2026-12-04: **nút thắt là domain shift giữa 3 corpus** (ASVP 70,6 % / CREMA-D 59,3 % / RAVDESS 57,5 %), không phải overfit nặng hay lớp chết — F1 7 lớp đều 0,589–0,704. Chi tiết + hướng khắc phục ở `docs/evaluation.md` mục 7d.

## 3. Main Features
| Độ ưu tiên | Tính năng | Lý do |
|------------|-----------|-------|
| Must | Data pipeline mặt (48×48, tập cân bằng 10k) + tiếng (mel 128×128, 21.109 mẫu), split seed 42, không leakage speaker | Không có dữ liệu sạch thì mọi model đều sai |
| Must | Face-CNN (ResNet-18) + Audio-CNN (VGG4) + late fusion — **đúng 2 model** | Yêu cầu cốt lõi của đề tài đa mô hình |
| Must | Eval 2 lớp (model + pipeline) — `python -m src.evaluation` | Chứng minh metric và cho giảng viên chấm không cần mạng |
| Must | Web client realtime (camera + micro) chạy 100% trong trình duyệt | Trình diễn trực tiếp, không cần server |
| Should | Confusion matrix per-class + phân tích theo nguồn dữ liệu | Phân tích lỗi trung thực, tăng điểm báo cáo |
| Should | Log chi tiết từng tensor tham số (`params.csv`) | Thấy rõ tham số nào đứng yên, tham số nào bất ổn |
| Could | Hyperparameter tuning (khối T — code đã có: `src/training/tuner.py`, `configs/tuning_space.yaml`; chưa chạy train thật) | Vượt baseline sau khi chốt cấu hình |

✅ Đã xong: `report.html` offline (bước VISUALIZE) · Demo 1 lệnh `python -m src.demo` (bước DEMO).

Out of scope MVP: nhiều người cùng lúc, video dài, 4 nhãn ASVP còn lại (pleasure/pain/disappointment/breath), mobile/edge yếu.

## 4. System Architecture
```
[Ảnh mặt 48×48 xám → 96×96] ──► [FaceCNN: ResNet-18 1 kênh] ──► p_mặt[7] ─┐
                                                                       ├─► [Late Fusion] ──► emotion + confidence
[WAV 16 kHz] ──► [Mel 128×128 chuẩn librosa] ──► [AudioCNN: VGG4 4 khối] ──► p_tiếng[7] ─┘
```

Chi tiết xem `docs/architecture.md`, luồng dữ liệu xem `docs/data-flow.md`, API từng module xem `docs/api.md`.

## 5. Folder Structure
```
DAKHDL/
├── data/                  # dữ liệu (gitignore) — raw / processed / splits
├── src/                   # source code Python
│   ├── data/              # load, augment, split (mặt + tiếng)
│   ├── models/            # FaceCNN (ResNet-18), AudioCNN (VGG4), fusion
│   ├── training/          # trainer + trainer_legacy + train_cli.py
│   ├── evaluation/        # metrics + CLI + visualize + visualize_html
│   └── demo/              # demo 1 lệnh + app realtime + assets/ (Haar cascade)
├── configs/               # data_config / model_config / train_config / eval_config + face.yaml / audio.yaml
├── results/
│   ├── runs/<timestamp>/  # results.json, metrics.json, config.yaml, epochs.csv, plots/, report.html
│   ├── demo/<timestamp>/  # result.json + index.html
│   └── eda/               # biểu đồ EDA (artifact, sinh bởi scripts/oneoff/viz_*.py)
├── notebooks/             # EDA, train_colab.ipynb, tune_{face,audio}_colab.ipynb
├── scripts/               # entrypoint còn dùng: check_data, prepare_data10k, export_runs_to_onnx, plot_logs, check_pending_modules, optimize_onnx_models, run_realtime.sh
│   └── oneoff/            # script dùng một lần (phân tích khả thi, MILP/CP-SAT cân bằng split, vẽ EDA) — xem scripts/oneoff/README.md
├── tests/unit/            # unit test
├── docs/                  # 23 file tài liệu (architecture, api, data-flow, evaluation...)
├── web/                   # web client React + Vite + ONNX Runtime Web
├── docker/                # (gitignore) cấu hình MS SQL Server 2022 cho môn HQTCSDL
├── .cursor/skills/        # skill ai-fusion-workflow (chuẩn làm việc của repo)
├── MODEL_WORKFLOW.md      # tài liệu kỹ thuật chi tiết luồng xử lý, tham số, hiệu năng
├── PROMPTING_LOG.md/.csv  # nhật ký prompt AI (2 file khớp 1-1)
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
python -m src.data.make_splits                      # FER2013 + RAVDESS + CREMA-D + ASVP-ESD
python scripts/prepare_data10k.py --root <data_root>  # bộ cân bằng 10k (checkpoint nhánh mặt)

# 5. Train (2 nhánh, 2 model)
python -m src.training.train_cli --config configs/face.yaml  --set data_root=<data_root>
python -m src.training.train_cli --config configs/audio.yaml --set data_root=<data_root>

# 6. Evaluate (model + fusion) → results/runs/<ts>/metrics.json
python -m src.evaluation --face-ckpt <ckpt> --face-test-csv data/splits/face_test.csv \
  --audio-ckpt <ckpt> --audio-test-csv data/splits/audio_test_proc.csv --data-root <data_root>

# 7. Visualize (sinh report.html offline) + Demo 1 lệnh
python -m src.evaluation.visualize --run-dir results/runs/<timestamp>
python -m src.demo --image <anh_mat> --audio <wav> \
  --face-ckpt results/runs/<face_ts>/best.pt --audio-ckpt results/runs/<audio_ts>/best.pt

# 8. Test
python -m pytest tests/unit -q
python scripts/check_pending_modules.py
```

### App realtime (camera + micro)
```bash
bash scripts/run_realtime.sh          # Linux/Mac
# Windows: python -m src.demo.realtime_app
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
python -m src.training.train_cli --config configs/face.yaml --set num_classes=7 train.lr=0.0005 model.input_size=96
```
Tiếp tục run bị ngắt: `python -m src.training.train_cli --config configs/face.yaml --run-dir results/runs/<tên> --resume`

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
  "emotion": "surprise",
  "emotion_vi": "Ngạc nhiên",
  "confidence": 0.74,
  "probs_face": [0.41, 0.08, 0.11, 0.19, 0.07, 0.06, 0.08],
  "probs_audio": [0.52, 0.05, 0.09, 0.12, 0.08, 0.05, 0.09],
  "probs_fused": [0.47, 0.06, 0.10, 0.15, 0.08, 0.06, 0.08],
  "inference_time_ms": 23,
  "num_classes": 7
}
```
> Giá trị trên là **ví dụ minh hoạ theo định dạng**, không phải output của một run cụ thể. Định dạng thật ghi trong `docs/api.md`.

## 8. Results
Lần chạy mới nhất nằm ở `results/runs/<timestamp>/` — mỗi run có `results.json` (kết quả train), `metrics.json` (kết quả eval), `epochs.csv`, `per_class.csv`, `confusion_{val,test}.png`, `report.html`.

| Metric | Target | Đạt được | Run | Kết quả |
|--------|--------|----------|-----|---------|
| Face accuracy (7 lớp) | ≥ 0,65 | **0,7121** | `20261202-055803` | ✅ ĐẠT |
| Face macro-F1 (7 lớp) | ≥ 0,60 | **0,7140** | `20261202-055803` | ✅ ĐẠT |
| Audio accuracy (7 lớp) | ≥ 0,70 | **0,6480** | `20261117-063812` | ❌ CHƯA ĐẠT (thiếu 5,2 điểm) |
| Audio macro-F1 (7 lớp) | ≥ 0,60 | **0,6411** | `20261117-063812` | ✅ ĐẠT |
| Fusion accuracy (geometric, w=0,5) | ≥ 0,70 | **0,8292** | `20261204-0100` | ✅ ĐẠT |
| Fusion macro-F1 | ≥ 0,60 | **0,8258** | `20261204-0100` | ✅ ĐẠT |
| Fusion hơn nhánh đơn tốt nhất | ≥ +0,03 | **+0,1118** | `20261204-0100` | ✅ ĐẠT |
| Latency end-to-end | ≤ 200 ms | chưa đo trên GPU lab | — | ⏳ |
| `report.html` | < 10 MB, offline | **≈ 256 KB, 0 URL ngoài** | — | ✅ ĐẠT |

## 9. Limitations
- **Fusion đánh giá bằng cặp ghép giả lập**: ảnh mặt và âm thanh đến từ các bộ dữ liệu độc lập, không cùng một người. Lợi ích fusion có thể **cao hơn** so với dữ liệu ghép cặp thật. Cần data audio-video cùng clip để kết luận chắc hơn.
- **Lớp `surprise` ở nhánh tiếng chỉ có ở ASVP-ESD** → model có thể học "bộ nào thu âm"; đã tách kết quả theo nguồn để đối chiếu.
- **Nhánh tiếng chưa đạt ngưỡng 0,70** → đã chẩn đoán là **domain shift giữa 3 corpus**, không phải lỗi model. Hướng khắc phục đã định: augmentation mô phỏng điều kiện ghi âm → train lâu hơn + LR cao hơn → tăng `label_smoothing` → mới đến đổi kiến trúc (xem `docs/evaluation.md` mục 7d).
- **Chưa đo latency end-to-end** trên đúng phần cứng mục tiêu (GPU lab).
- **Chưa chạy hyperparameter tuning** (random search, 5 siêu tham số × 5 giá trị) — baseline hiện tại dùng cấu hình đã khớp checkpoint. *Code tuning đã có trong repo (`src/training/tuner.py`, `variant_search.py`, `baseline.py`, `colab_perf.py`, `configs/tuning_space.yaml`); cần máy có GPU + dữ liệu đầy đủ để chạy.*
- **Dữ liệu audio để train không nằm trong repo** (`data/` bị gitignore) — phần train nhánh tiếng chạy ở máy có GPU + 3 corpus đầy đủ.

## 10. Future Improvements
- Chạy hyperparameter tuning (random search seed 42, chọn theo `val_f1_macro`) để vượt baseline — lệnh: `python -m src.training.tuner --branch face --space configs/tuning_space.yaml --trials 30` (xem `docs/plan_remaining.md` khối T).
- Tune trọng số late fusion trên tập val (`tune_on_val: true`).
- Thu thập dữ liệu audio-video cùng clip để đánh giá fusion trên cặp thật.
- Đo latency end-to-end trên GPU lab và bổ sung vào `report.html`.

---

Được duy trì với skill **ai-fusion-workflow** (`.cursor/skills/ai-fusion-workflow/`).
Xem `docs/AI_Usage.md` để biết cách AI được sử dụng trong project và `docs/progress_status.md` để biết trạng thái chi tiết.
