"""Các script tiện ích của project.

Có `__init__.py` để `from scripts.<module> import ...` hoạt động khi chạy
pytest từ thư mục gốc repo (test `tests/unit/test_mel_standard.py` cần import
`scripts.prepare_datviet`).

Không đặt logic trong file này — chỉ là marker cho package.
"""
