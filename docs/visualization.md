# Visualization — Trực quan hóa bằng report.html offline

> Chuẩn render báo cáo một file HTML duy nhất, mở bằng double-click, không cần mạng.

## Trạng thái: ĐÃ TRIỂN KHAI

| File | Nội dung |
|---|---|
| `src/evaluation/visualize.py` | `plot_confusion_matrix()`, `plot_per_class_f1()`, `plot_loss_curve()`, `plot_f1_comparison()`, `load_metrics()` |
| `src/evaluation/visualize_html.py` | `build_report()` render 1 file HTML offline 100% |
| `scripts/viz_report.py` | Báo cáo EDA (bộ dữ liệu) — `results/eda/report.html` |

## 1. Nguyên tắc
- Một lần chạy chỉ sinh một `report.html` duy nhất trong `results/runs/<ts>/`.
- Offline 100%: không CDN, không font ngoài, ảnh nhúng base64, CSS inline.
- Số trong HTML phải khớp `metrics.json`, không sửa tay.
- Dung lượng mục tiêu dưới 10 MB để nộp bài và chấm offline.

## 2. Luồng render

```
results/runs/<ts>_eval_<branch>/metrics.json + plots/*.png
  → python -m src.evaluation.visualize_html --run-dir results/runs/<ts>_eval_<branch>
  → results/runs/<ts>_eval_<branch>/report.html
```

Hàm chính:

```python
from src.evaluation.visualize_html import build_report
build_report("results/runs/20261201-2300_eval_face")   # -> Path
```

## 3. Nội dung báo cáo (6 nhóm bắt buộc theo skill)

| # | Mục | Nguồn |
|---|-----|-------|
| 1 | Kết quả so với target | `metrics.splits[*].metrics` → bảng pass/fail |
| 2 | Đường cong huấn luyện | `plots/loss_curve.png` (loss train/val + F1/acc val) |
| 3 | Ma trận nhầm lẫn | `plots/confusion_{val,test}.png` |
| 4 | Chi tiết theo lớp | `metrics.splits.test.per_class` (precision/recall/F1/support) |
| 5 | Phân tích lỗi | `metrics.splits.test.error_analysis` (lớp yếu nhất + top nhầm lẫn) |
| 6 | Hiệu năng | inference time/mẫu, throughput, số tham số model |

## 4. Cơ chế nhúng ảnh offline

```python
def _img_b64(path, max_side=800) -> str:
    """Resize về max_side, nén JPEG q80, trả base64."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        r = max_side / max(w, h)
        im = im.resize((int(w*r), int(h*r)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")
```

→ Ảnh PNG 200–500 KB thành JPEG ~30–60 KB, giữ report.html dưới 1 MB.

## 5. Kiểm tra offline

```bash
python scripts/check_pipeline_e2e.py
```

Script kiểm tra:
- `report.html` tồn tại
- **không có** `src="http..."` hay `href="http..."` (tai ngoài)
- có đủ 6 mục nội dung bắt buộc

## 6. Báo cáo EDA (dữ liệu)

Tách biệt với báo cáo đánh giá model:

```bash
python scripts/viz_plots.py     # sinh results/eda/*.png + *.wav
python scripts/viz_report.py    # sinh results/eda/report.html
python scripts/check_report.py  # kiem tra so lieu khop manifest
```

`results/eda/report.html` — 2,37 MB, 27 ảnh + 10 audio nhúng base64, phân bố lớp train/val/test mặt + tiếng.

## 7. Bảng màu / style

CSS inline trong `visualize_html.py::CSS`, dark theme:
- nền `#0f1216`, card `#171c22`, chữ `#e6edf3`
- PASS `#3fb950`, FAIL `#f85149`, accent `#58a6ff`
- Font hệ thống (`ui-sans-serif, system-ui, ...`) — không tải font ngoài
