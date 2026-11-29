"""Module EVAL — đánh giá model.

Nội dung:
  - metrics.py        : compute_metrics() — accuracy, F1-macro, F1 theo lớp, confusion matrix
  - __main__.py       : CLI eval 1 nhánh trên val/test, ghi metrics.json
  - visualize.py      : (chưa triển khai) plot confusion matrix, loss curve
  - visualize_html.py : (chưa triển khai) render report.html offline

Đặc tả chi tiết: docs/evaluation.md, docs/visualization.md
Kế hoạch triển khai: docs/plan_remaining.md (bước B1 → B3, C1 → C2)
"""
from .metrics import compute_metrics, format_report

__all__ = ["compute_metrics", "format_report"]
