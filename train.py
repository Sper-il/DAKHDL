#!/usr/bin/env python
"""Kịch bản dòng lệnh huấn luyện một nhánh mô hình (khuôn mặt hoặc giọng nói).
Ví dụ sử dụng:
    python train.py --config configs/face.yaml  --set data_root=/content/data
    python train.py --config configs/audio.yaml --set data_root=/content/data train.epochs=40
    python train.py --config configs/audio_datviet.yaml --init-ckpt runs/audio_cnn_xxx/best.pt --set data_root=/content/data_datviet
    python train.py --config configs/face.yaml --run-dir runs/face_x --resume
"""
import argparse
import datetime
from pathlib import Path

from src.config_runtime import doc_cau_hinh
from src.training.trainer_legacy import huan_luyen


def chay_chuong_trinh():
    bo_phan_tich = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Giữ nguyên các cờ CLI (--config, --set, --run-dir, --resume, --init-ckpt) để tương thích lệnh chạy trên Colab
    bo_phan_tich.add_argument("--config", required=True, help="Đường dẫn file cấu hình YAML trong configs/")
    bo_phan_tich.add_argument("--set", nargs="*", default=[], metavar="KHÓA=GIÁ_TRỊ",
                              help="Ghi đè tham số cấu hình, vd: data_root=/content/data train.epochs=5")
    bo_phan_tich.add_argument("--run-dir", help="Thư mục lưu kết quả run (mặc định runs/<name>_<thời gian>)")
    bo_phan_tich.add_argument("--resume", action="store_true", help="Tiếp tục huấn luyện từ last.pt trong --run-dir")
    bo_phan_tich.add_argument("--init-ckpt", help="Nạp trọng số khởi tạo từ best.pt để tinh chỉnh (fine-tune)")
    tham_so_dong_lenh = bo_phan_tich.parse_args()

    cau_hinh = doc_cau_hinh(tham_so_dong_lenh.config, tham_so_dong_lenh.set)
    if tham_so_dong_lenh.run_dir:
        thu_muc_run = Path(tham_so_dong_lenh.run_dir)
    else:
        dau_thoi_gian = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        thu_muc_run = Path(cau_hinh["logging"]["out_dir"]) / f"{cau_hinh['name']}_{dau_thoi_gian}"
    if tham_so_dong_lenh.resume and not tham_so_dong_lenh.run_dir:
        bo_phan_tich.error("--resume cần truyền kèm --run-dir")

    huan_luyen(cau_hinh, thu_muc_run, resume=tham_so_dong_lenh.resume, init_ckpt=tham_so_dong_lenh.init_ckpt)


main = chay_chuong_trinh  # Bí danh giữ tương thích ngược

if __name__ == "__main__":
    chay_chuong_trinh()
