# Evaluation — Đánh giá 2 lớp Emotion Fusion

> Tài liệu đánh giá model + pipeline. Đồng bộ với `configs/eval_config.yaml` và `src/evaluation/`.

## Trạng thái: ĐÃ TRIỂN KHAI

| File | Nội dung |
|---|---|
| `src/evaluation/__main__.py` | CLI eval 1 nhánh (face/audio) trên val/test, sinh `metrics.json` + `plots/` |
| `src/evaluation/metrics.py` | `compute_metrics()` — accuracy, F1/precision/recall macro + per-class, confusion matrix |
| `src/evaluation/visualize.py` | `plot_confusion_matrix()`, `plot_per_class_f1()`, `plot_loss_curve()`, `plot_f1_comparison()` |
| `src/evaluation/visualize_html.py` | `build_report()` render `report.html` offline 100% |

## 1. Hai lớp đánh giá
- **Model level**: accuracy, F1 macro, confusion matrix, inference time trên từng nhánh.
- **Full pipeline**: latency end-to-end (preprocess + inference), ngưỡng đạt/không đạt, phân tích lỗi.
- Mọi con số báo cáo đều tái tạo được từ `results/runs/<ts>/metrics.json` + checkpoint + test split.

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

Target được **đọc từ config** (không hardcode trong code). Ngưỡng pass cuối: fusion ≥ 0,70 và hơn nhánh đơn tốt nhất ≥ 3 điểm, F1 macro ≥ 0,60.

## 3. Lệnh chạy

```bash
# Đánh giá nhánh mặt
python -m src.evaluation --branch face \
  --ckpt models/checkpoints/face/best.pt \
  --val-csv data/splits/face_hq_val.csv \
  --test-csv data/splits/face_hq_test.csv \
  --run-dir results/runs/<ts>_eval_face

# Đánh giá nhánh tiếng
python -m src.evaluation --branch audio \
  --ckpt models/checkpoints/audio/best.pt \
  --val-csv data/splits/audio_wav_hq_val.csv \
  --test-csv data/splits/audio_wav_hq_test.csv \
  --run-dir results/runs/<ts>_eval_audio

# Render report.html (offline 100%)
python -m src.evaluation.visualize_html --run-dir results/runs/<ts>_eval_face
```

| Flag | Tác dụng |
|---|---|
| `--branch {face,audio}` | Nhánh cần đánh giá |
| `--ckpt PATH` | Checkpoint (bắt buộc) |
| `--variant NAME` | Ghi đè variant trong config — **phải khớp checkpoint** |
| `--val-csv/--test-csv` | Manifest CSV |
| `--eval-config PATH` | Config target (mặc định `configs/eval_config.yaml`) |
| `--run-dir PATH` | Thư mục run (mặc định `results/runs/<ts>_eval_<branch>`) |
| `--out PATH` | Ghi thêm metrics.json ra vị trí khác |
| `--batch-size N` | Override batch size |

### 3.1 Tự dò số lớp — không hardcode, không đoán

Checkpoint 7 lớp cũ và 10 lớp mới phải eval được bằng cùng code. Thay vì đoán theo tên layer, code **thử load thật** với các giá trị `num_classes` khả dĩ và giữ giá trị load được (không có `size mismatch`):

```python
def load_state_with_probe(model_builder, state, device, branch, variant, cfg):
    guess = infer_num_classes(state)          # gợi ý đầu tiên
    candidates = [guess] + [c for c in range(2, 51) if c != guess]
    for n_cls in candidates:
        try:
            model = model_builder(branch, variant=variant, num_classes=n_cls,
                                  pretrained=False, ...)
            model.load_state_dict(state)        # <-- thử thật
            return model.to(device).eval()
        except RuntimeError as e:
            if "size mismatch" not in str(e):
                raise
            continue
    raise RuntimeError("Không dò được số lớp từ checkpoint")
```

Cách này đúng cho mọi kiến trúc (ResNet / EfficientNet / ViT / Conv-BiLSTM / Wav2Vec2) mà không cần biết trước tên layer.

## 4. Output

```
results/runs/<ts>_eval_<branch>/
├── metrics.json          # schema skill: {branch, checkpoint, commit, splits:{val,test}}
└── plots/
    ├── confusion_val.png
    └── confusion_test.png
```

## 5. Schema `metrics.json`

```json
{
  "branch": "face",
  "variant": "resnet50_gray",
  "checkpoint": "models/checkpoints/face/best.pt",
  "commit": "abc123",
  "time": "20261201-2300",
  "device": "cuda",
  "splits": {
    "test": {
      "metrics": {
        "accuracy":           {"value": 0.71, "target": 0.65, "passed": true},
        "f1_macro":           {"value": 0.62, "target": null, "passed": null},
        "inference_time_ms":  {"value": 3.4,  "target": null, "passed": null},
        "throughput_per_sec": {"value": 294.1, "target": null, "passed": null}
      },
      "n_samples": 7257,
      "per_class": [{"id": 0, "emotion": "angry", "emotion_vi": "Giận dữ",
                     "precision": 0.7, "recall": 0.6, "f1": 0.65,
                     "support": 950, "tp": 570, "fp": 244, "fn": 380}],
      "confusion_matrix": [[...]],
      "error_analysis": {
        "n_wrong": 2100,
        "worst_samples": [...],
        "top_confusions": [{"true": 1, "pred": 0, "count": 51}],
        "worst_classes": [{"emotion": "disgust", "support": 82,
                           "recall": 0.12, "fn": 72}]
      }
    }
  }
}
```

- `commit` = git hash hiện tại → truyết nguồn checkpoint.
- `error_analysis` gom case sai theo cặp (thực tế → dự đoán) + xếp hạng lớp yếu nhất theo recall.

## 6. `report.html` — offline 100%

```bash
python -m src.evaluation.visualize_html --run-dir results/runs/<ts>_eval_face
```

Sinh **1 file duy nhất**, không CDN, không font ngoài, ảnh núng base64 → mở bằng double-click.

Cấu trúc báo cáo:

| Mục | Nội dung |
|---|---|
| 1. Kết quả so với target | Bảng metric pass/fail cho mọi split |
| 2. Đường cong huấn luyện | `plots/loss_curve.png` (train/val loss + F1/acc) |
| 3. Ma trận nhầm lẫn | Confusion matrix val + test |
| 4. Chi tiết theo lớp | Precision/Recall/F1/Support từng lớp (test) |
| 5. Phân tích lỗi | Lớp yếu nhất + top nhầm lẫn |
| 6. Hiệu năng | Inference time/mẫu, throughput, số tham số |

Mọi số trong HTML lấy từ `metrics.json` — **không hardcode**, nên số phải khớp 100%.

## 7. Quy tắc chống gian lận metric
- Metric chỉ tính trên test set giữ riêng, mọi thử nghiệm trong lúc phát triển chỉ dùng val.
- Không tune trọng số fusion trên test, chỉ tune trên val (`tune_on_val: true`).
- Luôn báo per-class metric + confusion matrix, không chỉ báo accuracy trung bình.
- Đo latency trên đúng phần cứng mục tiêu (GPU lab, fallback CPU-only ghi rõ trong `device`).

## 8. Output cũ còn trong repo (tham chiếu, KHÔNG phải kết quả hợp lệ)

`results/runs/20261109-1704/` là output của lần eval cũ, chạy trên model **7 lớp** trước khi mở rộng lên 10 lớp:
- Confusion matrix 7×7, không có nhánh fusion.
- Face accuracy 0,176 / audio accuracy 0,387 — đều fail.
- `report.html` chỉ 2,7 KB, thiếu đồ thị loss, mẫu tốt/xấu, case tệ nhất.

**Không được trích dẫn các số này trong báo cáo.** Cần eval lại sau khi train full.
