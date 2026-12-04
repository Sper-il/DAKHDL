# Evaluation — Đánh giá 2 lớp Emotion Fusion

> Tài liệu đánh giá model + pipeline. Đồng bộ với `configs/eval_config.yaml` và `src/evaluation/`.

## Trạng thái: ĐÃ LÀM (phần EVAL) · VISUALIZE chưa làm

| File | Trạng thái | Nội dung |
|---|---|---|
| `src/evaluation/__main__.py` | ✅ có code | CLI eval — suy `num_classes` từ shape checkpoint, ghi `results.json` |
| `src/evaluation/metrics.py` | ✅ có code | `evaluate_branch()` + `evaluate_fusion()` (PyTorch) |
| `src/evaluation/metrics_legacy.py` | ✅ có code | Bản metric thuần NumPy, dùng trong vòng train |
| `src/evaluation/data.py` | ✅ có code | Nạp test split + ghép cặp face/audio cùng nhãn cho fusion |
| `src/evaluation/visualize.py` | ⏳ rỗng (0 byte) | `plot_confusion_matrix()` + `plot_loss_curve()` |
| `src/evaluation/visualize_html.py` | ⏳ rỗng (0 byte) | `build_report()` render HTML offline |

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
- `evaluate_branch(model, loader, device)`: accuracy, F1 macro, confusion matrix (7×7), `inference_time_ms` trung bình trên từng mẫu (đồng bộ CUDA khi đo).
- `evaluate_fusion(face_model, audio_model, loader_pairs, w_face, w_audio)`: yêu cầu cặp face/audio cùng nhãn trên 7 lớp chung, assert `yf == ya`, gộp qua `fuse_probs`, trả về accuracy, F1, confusion 7×7, latency, trọng số đã dùng.
- **Suy `num_classes` từ shape checkpoint** — không hardcode. Đọc `backbone.fc.weight` (mặt) / `head.5.weight` (tiếng) trước khi `load_state_dict`.

## 4. Lệnh chạy
```bash
# Cả 2 nhánh + fusion
python -m src.evaluation \
  --face-ckpt models/checkpoints/face/best.pt \
  --face-test-csv data/splits/face_test.csv \
  --audio-ckpt models/checkpoints/audio/best.pt \
  --audio-test-csv data/splits/audio_test.csv \
  --run-dir results/runs/<ts>
```

Output:
```
results/runs/<ts>/
├── results.json   # kết quả cuối (val, test), từng lớp, theo nguồn dữ liệu
├── plots/         # đồ thị train/val, heatmap tham số
└── report.html    # sinh ở bước visualize (⏳ chưa làm)
```

## 5. Đọc `results.json`
```json
{
  "num_classes": 7,
  "branches": {
    "face":  {"test_acc": 0.7121, "test_macro_f1": 0.7140},
    "audio": {"test_acc": 0.6480, "test_macro_f1": 0.6411}
  },
  "e2e_latency_ms": 42.5
}
```

Bảng pass/fail render lại trong `report.html`, số phải khớp 100% với JSON.

## 6. Quy tắc chống gian lận metric
- Metric chỉ tính trên test set giữ riêng, mọi thử nghiệm trong lúc phát triển chỉ dùng val.
- Không tune trọng số fusion trên test, chỉ tune trên val (`tune_on_val: true`).
- Luôn báo per-class metric + confusion matrix, không chỉ báo accuracy trung bình.
- Đo latency trên đúng phần cứng mục tiêu (GPU lab, fallback CPU-only ghi rõ).

## 7. Kết quả đã đạt (checkpoint 7 lớp)

| Nhánh | Run | Test Accuracy | Test Macro-F1 |
|-------|-----|---------------|---------------|
| Face (ResNet-18) | `results/runs/20261202-055803` | 0,7121 | 0,7140 |
| Audio (CNN 4 khối) | `results/runs/20261117-063812` | 0,6480 | 0,6411 |
| Fusion (late) | `results/runs/20261204-0100` | xem `fusion_results.json` | — |

Kết quả chi tiết theo từng lớp và theo nguồn dữ liệu nằm trong `results/runs/*/results.json`.

> ⚠️ Fusion được đánh giá bằng **cặp ghép giả lập** (ảnh mặt và âm thanh đến từ các bộ dữ liệu độc lập, không cùng một người). Lợi ích fusion có thể **cao hơn** so với dữ liệu ghép cặp thật — đã ghi rõ cảnh báo `PAIRING_NOTE` trong `results.json`.

> ⚠️ Output cũ `results/runs/20261109-1704/` chạy trên model 7 lớp trước khi sửa code (face acc 0,176 / audio acc 0,387 — đều fail, không có nhánh fusion). **Không được trích dẫn các số này trong báo cáo.**
