"""Module EVAL — đo metric cho 3 nhánh (mặt / tiếng / fusion).

Cấu trúc:
  - data.py            : dựng dataset/loader cho test từ checkpoint + CSV, ghép cặp mặt-tiếng
  - metrics.py         : evaluate_branch(), evaluate_fusion(), per-class F1, top-k, breakdown theo nguồn
  - metrics_legacy.py  : hàm metric thuần NumPy dùng bởi vòng train (nhanh, không phụ thuộc PyTorch)
  - __main__.py        : CLI `python -m src.evaluation` -> ghi metrics.json

Đặc tả chi tiết: docs/evaluation.md, docs/plan_remaining.md (bước 2.1 → 2.3)
"""
