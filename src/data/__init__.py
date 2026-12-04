"""Module data: load, augment, split cho nhánh mặt và nhánh tiếng.

Cấu trúc:
  - `labels.py`       — thứ tự nhãn cảm xúc dùng chung (7 lớp gốc / 10 lớp đầy đủ / 4 lớp DataViet)
  - `data_utils.py`   — đọc CSV/npy thuần NumPy/Pandas, tính mean/std
  - `datasets.py`     — `TapDuLieuKhuonMat`, `TapDuLieuGiongNoi` + `dung_bo_du_lieu`
"""
