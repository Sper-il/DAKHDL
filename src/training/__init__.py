"""Module training: vòng lặp huấn luyện và hỗ trợ log.

Cấu trúc:
  - `trainer_legacy.py` — vòng train đầy đủ của dự án (log chi tiết từng tham số, checkpoint, resume)
  - `logging_utils.py` — `BoGhiNhatKyRun` ghi train.log / CSV / TensorBoard
  - `param_tracker.py` — `BoTheoDoiThamSo` theo dõi mức thay đổi từng tensor tham số
"""
