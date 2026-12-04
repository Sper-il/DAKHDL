# Evaluation — Đánh giá 2 lớp Emotion Fusion

> Tài liệu đánh giá model + pipeline. Đồng bộ với `configs/eval_config.yaml` và `src/evaluation/`.

## Trạng thái: ĐÃ LÀM (EVAL ✅ · VISUALIZE ✅)

| File | Trạng thái | Nội dung |
|---|---|---|
| `src/evaluation/__main__.py` | ✅ có code | CLI eval — suy `num_classes` từ shape checkpoint, ghi `metrics.json` |
| `src/evaluation/metrics.py` | ✅ có code | `evaluate_branch()` + `evaluate_fusion()` (PyTorch) |
| `src/evaluation/metrics_legacy.py` | ✅ có code | Bản metric thuần NumPy, dùng trong vòng train |
| `src/evaluation/data.py` | ✅ có code | Nạp test split + ghép cặp face/audio cùng nhãn cho fusion |
| `src/evaluation/visualize.py` | ✅ có code | `plot_confusion_matrix()` + `plot_loss_curve()` + `plot_per_class_f1()` + `plot_weight_curve()` + `render_all_plots()` |
| `src/evaluation/visualize_html.py` | ✅ có code | `build_report()` render HTML offline + `build_demo_page()` cho demo |
| `src/evaluation/evaluate_cli.py` | ✅ có code | CLI đánh giá 1 nhánh (đọc từ script gốc `evaluate.py`) |
| `src/evaluation/fuse_cli.py` | ✅ có code | CLI quét trọng số fusion `w_face` (đọc từ script gốc `fuse_eval.py`) |

## 1. Hai lớp đánh giá
- **Model level**: accuracy, F1 macro, confusion matrix, inference time trên từng nhánh.
- **Full pipeline**: latency end-to-end (preprocess + inference + fusion), ngưỡng đạt/không đạt, phân tích lỗi.
- Mọi con số báo cáo đều tái tạo được từ `results/runs/<ts>/results.json` + checkpoint + test split.

## 2. Config đánh giá
File `configs/eval_config.yaml`:

```yaml
metrics: [accuracy, f1_macro, confusion_matrix, inference_time_ms]
targets:
  accuracy_face: 0.65
  accuracy_audio: 0.70
  accuracy_fusion: 0.70
  e2e_latency_ms: 200
report_html: results/runs/<ts>/report.html
```

Ngưỡng pass cuối: fusion ≥ 0,70 và hơn nhánh đơn tốt nhất ≥ 3 điểm, F1 macro ≥ 0,60.

## 3. Hàm metric (`src/evaluation/metrics.py`)
- `evaluate_branch(model, loader, device, num_classes=None, use_amp=False)`: accuracy, F1 macro, confusion matrix (7×7), `inference_time_ms` trung bình trên từng mẫu (đồng bộ CUDA khi đo), + `per_class`, `top2_accuracy`, `loss`, `latency_p50_ms`, `latency_p95_ms`.
- `evaluate_fusion(face_model, audio_model, loader_pairs, w_face, w_audio, device, num_classes)`: yêu cầu cặp face/audio cùng nhãn trên 7 lớp chung, assert `yf == ya`, gộp qua `fuse_probs`, trả về accuracy, F1, confusion 7×7, latency, trọng số đã dùng.
- `evaluate_fusion_weights(pf, pa, y_true, weights, num_classes, method)`: quét nhiều trọng số `w_face` trên cặp đã tính xác suất (chạy forward **một lần**).
- `evaluate_by_source(y_true, y_pred, sources, num_classes)`: tách kết quả theo nguồn dữ liệu (ASVP / CREMA-D / RAVDESS) để kiểm tra domain shift.
- **Suy `num_classes` từ shape checkpoint** — không hardcode. Đọc `backbone.fc.1.weight` (mặt) / `head.5.weight` (tiếng) trước khi `load_state_dict`.

## 4. Lệnh chạy
```bash
# Cả 2 nhánh + fusion
python -m src.evaluation \
  --face-ckpt results/runs/20261202-055803/best.pt \
  --face-test-csv data/splits/face_test.csv \
  --audio-ckpt results/runs/20261117-063812/best.pt \
  --audio-test-csv data/splits/audio_test_proc.csv \
  --run-dir results/runs/<ts>

# Chỉ 1 nhánh
python -m src.evaluation --face-ckpt <ckpt> --face-test-csv data/splits/face_test.csv \
  --run-dir results/runs/<ts>
```

Tham số chính: `--face-ckpt`, `--audio-ckpt`, `--face-test-csv`, `--audio-test-csv`, `--run-dir`, `--split` (mặc định `test`), `--data-root`, `--splits-dir`, `--device` (`auto`/`cpu`/`cuda`/`mps`), `--method` (`arithmetic`/`geometric`), `--w-face`, `--w-grid`, `--use-amp`, `--config` (mặc định `configs/eval_config.yaml`).

> ⚠️ **Phải truyền `--face-test-csv` / `--audio-test-csv`** nếu CSV không nằm ở vị trí mặc định. Mặc định CLI tự dò `face_<split>.csv` và `audio_<split>_proc.csv` trong `--splits-dir` (mặc định `data/splits/`). Nếu không tìm thấy sẽ raise `FileNotFoundError` — đây là hành vi **đúng**, không phải bug.

Output:
```
results/runs/<ts>/
├── metrics.json    # kết quả cuối của bước EVAL: val, test, từng lớp, theo nguồn, latency
├── results.json    # kết quả của bước TRAIN (trainer_legacy) — schema khác, vẫn hữu ích
├── plots/          # đồ thị train/val, heatmap tham số
└── report.html     # sinh ở bước visualize (✅ đã làm)
```

## 5. Đọc `metrics.json` (output của bước EVAL)

```json
{
  "run_dir": "results/runs/<ts>",
  "git_commit": "<sha>",
  "split": "test",
  "device": "cuda",
  "fusion_method": "geometric",
  "num_classes": 7,
  "branches": {
    "face":  {"accuracy": 0.7121, "f1_macro": 0.7140, "confusion_matrix": [[...]],
              "inference_time_ms": 12.3, "latency_p50_ms": 11.9, "latency_p95_ms": 14.1,
              "per_class": [...], "top2_accuracy": 0.90, "loss": 0.97, "n": 10500,
              "target": 0.65, "passed": true, "checkpoint": "..."},
    "audio": {"accuracy": 0.6480, "f1_macro": 0.6411, "...": "..."}
  },
  "fusion": {"accuracy": 0.8292, "f1_macro": 0.8258, "w_face": 0.5, "w_audio": 0.5,
             "e2e_latency_ms": 25.1, "latency_p50_ms": 24.8, "latency_p95_ms": 27.3,
             "gain_over_best_branch": 0.1171, "min_gain_required": 0.03, "gain_passed": true},
  "e2e_latency_ms": 25.1,
  "e2e_latency_target_ms": 200,
  "e2e_latency_passed": true
}
```

Bảng pass/fail render lại trong `report.html`, số phải khớp 100% với JSON.

> ℹ️ **`metrics.json` ≠ `results.json`.** `results.json` do `trainer_legacy.py` ghi ra (schema: `branch`, `best_epoch`, `best_val`, `splits.{val,test}`); `metrics.json` do `src/evaluation/__main__.py` ghi ra (schema: `branches`, `fusion`, `e2e_latency_ms`). `visualize_html.load_metrics()` ưu tiên `metrics.json`, fallback `results.json`.

## 6. Quy tắc chống gian lận metric
- Metric chỉ tính trên test set giữ riêng, mọi thử nghiệm trong lúc phát triển chỉ dùng val.
- Không tune trọng số fusion trên test, chỉ tune trên val (`tune_on_val: true`).
- Luôn báo per-class metric + confusion matrix, không chỉ báo accuracy trung bình.
- Đo latency trên đúng phần cứng mục tiêu (GPU lab, fallback CPU-only ghi rõ).

## 7. Kết quả đã đạt (checkpoint 7 lớp)

### 7a. Đánh giá từng nhánh độc lập (`results/runs/*/results.json`)

| Nhánh | Run | Test Accuracy | Test Macro-F1 |
|-------|-----|---------------|---------------|
| Face (ResNet-18 96×96) | `results/runs/20261202-055803` | **0,7121** | **0,7140** |
| Audio (CNN VGG4 128×128) | `results/runs/20261117-063812` | **0,6480** | **0,6411** |

### 7b. Đánh giá trên tập ghép cặp 20 seeds (`results/runs/20261204-0100/fusion_results.json`)

> Tập ghép cặp được sinh ngẫu nhiên theo nhãn (20 seed) → số liệu nhánh đơn ở đây **khác nhẹ** so với đánh giá độc lập ở 7a.

| Cấu hình | Test Accuracy | Test Macro-F1 |
|---|---|---|
| Chỉ mặt (`w_face=1.0`) | 0,7174 ± 0,0065 | 0,7154 ± 0,0074 |
| Chỉ tiếng (`w_face=0.0`) | 0,6480 ± 0,0000 | 0,6411 ± 0,0000 |
| **Fusion geometric (`w_face=0.5`)** | **0,8292 ± 0,0047** | **0,8258 ± 0,0046** |

F1 từng lớp của fusion: happy 0,900 · surprise 0,908 · angry 0,830 · disgust 0,822 · neutral 0,791 · fear 0,773 · sad 0,756.

`w_face=0.5` là giá trị tối ưu trên **val** (`fusion_curve.csv`: val macro-F1 tăng đều 0,658 → 0,817 cho `w_face` 0,0 → 0,4, đạt đỉnh ở 0,5).

### 7c. Đối chiếu ngưỡng trong `configs/eval_config.yaml`

| Ngưỡng | Yêu cầu | Thực tế | Kết quả |
|---|---|---|---|
| `accuracy_face` | ≥ 0,65 | 0,7121 (độc lập) / 0,7174 (ghép cặp) | ✅ ĐẠT |
| `accuracy_audio` | ≥ 0,70 | 0,6480 | ❌ CHƯA ĐẠT (thiếu 5,2 điểm) |
| `accuracy_fusion` | ≥ 0,70 | 0,8292 | ✅ ĐẠT |
| `min_gain_over_best_branch` | ≥ +0,03 | **+0,1118** (0,8292 − 0,7174) | ✅ ĐẠT |
| `e2e_latency_ms` | ≤ 200 | chưa đo trên GPU lab | ⏳ |

#### 7d. Chẩn đoán nhánh tiếng (vì sao thiếu 5,2 điểm) — 2026-12-04

Đã phân tích `epochs.csv`, `params.csv`, `steps.csv`, `per_class.csv` và `by_source` của run `20261117-063812`. Kết luận: **không phải overfit nặng, không phải lớp chết, không phải sai label mapping**.

| Chỉ số | Số liệu | Kết luận |
|---|---|---|
| train_acc 0,8192 vs val_acc 0,6611 | gap 15,8 điểm | overfit vừa phải; train loss 0,903 còn giảm → model **chưa bão hoà** |
| best epoch 56/60, LR đã về ~1e-5 | Cosine cạn | học đã ngừng hiệu quả → **cần thêm epoch hoặc LR cao hơn** |
| F1 từng lớp 0,589 – 0,704 | rất đều, không lớp nào chết | vấn đề là **độ lệch phân bố**, không phải thiếu dữ liệu lớp |
| `precision < recall` ở disgust/sad/fear | dự đoán quá rộng | thiếu **regularization**, không thiếu capacity |
| 19/28 tensor tham số `update_ratio` < 0,001 | phần lớn "đứng yên" | LR quá nhỏ ở cuối → khó thoát vùng phẳng |

**Nút thắt chính là domain shift giữa 3 corpus:**

| Nguồn | Test acc | Ghi chú |
|---|---|---|
| ASVP-ESD | 70,57 % | 1.563 mẫu — chủ yếu *Speech*, đủ 6 mã cảm xúc |
| CREMA-D | 59,26 % | 1.468 mẫu — 91 speaker, **chỉ 6 lớp** (không có `surprise`) |
| RAVDESS | 57,50 % | chỉ 120 mẫu test — quá nhỏ để đáng tin |

Model nhận diện tốt "giọng kiểu ASVP" nhưng kém "giọng kiểu CREMA-D/RAVDESS" → đây là hiện tượng kinh điển khi gộp nhiều corpus khác bản ghi, không phải lỗi code.

**Hướng khắc phục (xếp theo chi phí/hiệu quả):**

1. **Tăng augmentation đa dạng** — thêm augmentation *mô phỏng điều kiện ghi âm* khác nguồn: tăng/giảm gain, thêm nhiễu nền, dịch pitch nhẹ, đổi tốc độ (speed perturbation). Đây là cách rẻ nhất và trực tiếp nhắm domain shift.
2. **Train lâu hơn + LR cao hơn** — 60 epoch đã hạ LR về 1e-5 và học ngừng hiệu quả. Dùng `epochs: 100` với `warmup_epochs: 5`, `min_lr_ratio: 0.05`, hoặc dùng scheduler OneCycle.
3. **Thêm `weight_decay` mạnh hơn + `label_smoothing`** — hiện đã có 0,1; tăng `label_smoothing` lên 0,15–0,2 để giảm over-confidence (giải thích `precision < recall`).
4. **Tách model theo nguồn rồi ensemble** — nhiều việc, hiệu quả nhưng phức tạp, chỉ làm nếu 1–3 chưa đủ.
5. **Nới ngưỡng** — sau khi chốt thang 7 lớp, hạ `accuracy_audio` xuống 0,60 trong `configs/eval_config.yaml` và ghi rõ lý do trong báo cáo.

> ⚠️ **Cần biết trước khi tuning:** ngưỡng 0,70 cho nhánh tiếng được đặt khi thiết kế ban đầu, **trước** khi biết đặc điểm của 3 corpus. Với 21.109 mẫu từ 3 nguồn không đồng nhất, 0,6480 là kết quả **trung thực** chứ không phải model "chưa đủ cố". Chọn giữa (2)/(3)/(5) cần căn cứ vào tiêu chí chấm bài, không nên chỉ để đạt con số.

> ⚠️ Output cũ `results/runs/20261109-1704/` chạy trên model 7 lớp trước khi sửa code (face acc 0,176 / audio acc 0,387 — đều fail, không có nhánh fusion). **Không được trích dẫn các số này trong báo cáo.**
