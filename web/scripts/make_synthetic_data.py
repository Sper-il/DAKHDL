#!/usr/bin/env python
"""Tạo bộ dữ liệu GIẢ có cùng cấu trúc với dữ liệu thật để chạy thử nhanh (smoke test) toàn bộ pipeline.
Cách chạy:
    python scripts/make_synthetic_data.py --out /tmp/fake_emotion
Khuôn mặt: dải sáng dọc theo lớp; Giọng nói: dải năng lượng ngang theo lớp -> mô hình học được nên loss giảm.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def tao_anh_mat_gia(nhan_lop, bo_ngau_nhien):
    """Tạo ảnh xám 48x48 giả có một dải dọc sáng đặc trưng cho từng `nhan_lop`."""
    anh = bo_ngau_nhien.normal(90, 20, (48, 48))
    cot_bat_dau = 2 + nhan_lop * 4
    anh[:, cot_bat_dau:cot_bat_dau + 4] += 90
    return np.clip(anh, 0, 255).astype(np.uint8)


def tao_pho_mel_gia(nhan_lop, bo_ngau_nhien):
    """Tạo ma trận phổ Mel 128x128 (thang dB -80..0) giả có dải tần năng lượng cao theo `nhan_lop`."""
    pho_mel = bo_ngau_nhien.normal(-65, 6, (128, 128))
    hang_bat_dau = 4 + nhan_lop * 11
    pho_mel[hang_bat_dau:hang_bat_dau + 8, :] = bo_ngau_nhien.normal(-25, 5, (8, 128))
    return np.clip(pho_mel, -80, 0).astype(np.float32)


def tao_du_lieu_gia():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__)
    bo_phan_tich.add_argument("--out", required=True, help="Thư mục đầu ra chứa dữ liệu giả")
    bo_phan_tich.add_argument("--per-class", type=int, default=24, help="Số mẫu mỗi lớp ở tập train")
    bo_phan_tich.add_argument("--seed", type=int, default=0, help="Hạt giống ngẫu nhiên")
    tham_so = bo_phan_tich.parse_args()

    bo_ngau_nhien = np.random.default_rng(tham_so.seed)
    thu_muc_goc = Path(tham_so.out)
    thu_muc_splits = thu_muc_goc / "data" / "splits"
    thu_muc_splits.mkdir(parents=True, exist_ok=True)
    so_mau_theo_tap = {
        "train": tham_so.per_class,
        "val": max(4, tham_so.per_class // 4),
        "test": max(4, tham_so.per_class // 4),
    }
    danh_sach_nguon = ["asvp", "crema", "ravdess"]
    for tap_chia, so_mau_moi_lop in so_mau_theo_tap.items():
        # Nhánh mặt: lớp 8, 9 ít mẫu giống phân bố dữ liệu thật
        cac_dong_mat = []
        for nhan in range(10):
            so_luong = so_mau_moi_lop if nhan < 8 else max(2, so_mau_moi_lop // 6)
            for _ in range(so_luong):
                chuoi_pixel = " ".join(map(str, tao_anh_mat_gia(nhan, bo_ngau_nhien).ravel()))
                cac_dong_mat.append({
                    "label": nhan,
                    "pixels": chuoi_pixel,
                    "Usage": "Training" if tap_chia == "train" else "PrivateTest",
                })
        pd.DataFrame(cac_dong_mat).sample(frac=1, random_state=tham_so.seed).to_csv(
            thu_muc_splits / f"face_{tap_chia}.csv", index=False
        )

        # Nhánh tiếng
        thu_muc_mel = thu_muc_goc / "data" / "processed" / "audio" / tap_chia
        thu_muc_mel.mkdir(parents=True, exist_ok=True)
        cac_dong_tieng, dem_file = [], 0
        for nhan in range(10):
            so_luong = so_mau_moi_lop if nhan < 8 else max(2, so_mau_moi_lop // 6)
            for _ in range(so_luong):
                ten_file_npy = f"{tap_chia}_{dem_file:05d}_label{nhan}.npy"
                np.save(thu_muc_mel / ten_file_npy, tao_pho_mel_gia(nhan, bo_ngau_nhien))
                cac_dong_tieng.append({
                    "mel_path": f"data/processed/audio/{tap_chia}/{ten_file_npy}",
                    "label": nhan,
                    "speaker": f"{tap_chia}_spk{dem_file % 6}",
                    "source": danh_sach_nguon[(nhan + dem_file) % 3],
                })
                dem_file += 1
        pd.DataFrame(cac_dong_tieng).sample(frac=1, random_state=tham_so.seed).to_csv(
            thu_muc_splits / f"audio_{tap_chia}_proc.csv", index=False
        )
    print(f"Đã tạo data giả tại {thu_muc_goc}")


# Bí danh tiếng Anh giữ tương thích ngược
face_img = tao_anh_mat_gia
mel = tao_pho_mel_gia
main = tao_du_lieu_gia

if __name__ == "__main__":
    tao_du_lieu_gia()
