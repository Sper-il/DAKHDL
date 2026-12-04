#!/usr/bin/env python
"""Kiểm tra tính toàn vẹn của dữ liệu trước khi huấn luyện (chỉ cần NumPy + Pandas).
Cách chạy:
    python scripts/check_data.py --data-root /content/data
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import data_utils as du  # noqa: E402
from src.data.labels import DANH_SACH_CAM_XUC_EN  # noqa: E402


def kiem_tra_du_lieu():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__)
    bo_phan_tich.add_argument("--data-root", required=True, help="Thư mục gốc chứa data/splits")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_splits = du.tim_thu_muc_splits(tham_so.data_root)
    print(f"splits_dir = {thu_muc_splits}\n")
    for nhanh in ("face", "audio"):
        print(f"===== {nhanh} =====")
        hop_le = True
        for tap_chia in ("train", "val", "test"):
            try:
                duong_dan_csv = du.duong_dan_csv_split(thu_muc_splits, nhanh, tap_chia)
            except FileNotFoundError as loi:
                print(f"  THIẾU: {loi}")
                hop_le = False
                continue
            bang_df = pd.read_csv(duong_dan_csv, usecols=lambda cot: cot != "pixels")
            cot_nhan = "label" if "label" in bang_df.columns else "emotion"
            dem_lop = bang_df[cot_nhan].value_counts().sort_index()
            print(
                f"  {tap_chia:<5} {len(bang_df):>6} mẫu | "
                + ", ".join(
                    f"{DANH_SACH_CAM_XUC_EN[int(k)]}={v}"
                    for k, v in dem_lop.items() if int(k) < len(DANH_SACH_CAM_XUC_EN)
                )
            )
            if nhanh == "audio":
                if "speaker" in bang_df.columns:
                    print(f"        {bang_df['speaker'].nunique()} người nói")
                if "source" in bang_df.columns:
                    bang_cheo = pd.crosstab(bang_df["source"], bang_df[cot_nhan]).to_string().replace("\n", "\n          ")
                    print("        nguồn x nhãn:\n" + bang_cheo)
                try:
                    danh_sach_file = du.giai_quyet_duong_dan(tham_so.data_root, bang_df["mel_path"].tolist())
                    bo_ngau_nhien = np.random.default_rng(0)
                    for vi_tri in bo_ngau_nhien.choice(len(danh_sach_file), size=min(3, len(danh_sach_file)), replace=False):
                        pho_mel = np.load(danh_sach_file[vi_tri])
                        print(
                            f"        mẫu {danh_sach_file[vi_tri].name}: shape={pho_mel.shape} "
                            f"min={pho_mel.min():.1f} max={pho_mel.max():.1f} mean={pho_mel.mean():.1f}"
                        )
                except Exception as loi:
                    print(f"  LỖI đường dẫn mel: {loi}")
                    hop_le = False
        if nhanh == "audio":
            try:
                tap_nguoi_noi = {
                    tap: set(pd.read_csv(du.duong_dan_csv_split(thu_muc_splits, "audio", tap))["speaker"])
                    for tap in ("train", "val", "test")
                }
                print(
                    f"  người nói trùng giữa các tập: train∩val={len(tap_nguoi_noi['train'] & tap_nguoi_noi['val'])}, "
                    f"train∩test={len(tap_nguoi_noi['train'] & tap_nguoi_noi['test'])}, "
                    f"val∩test={len(tap_nguoi_noi['val'] & tap_nguoi_noi['test'])} (nên = 0)"
                )
            except Exception:
                pass
        print(f"  => {'OK' if hop_le else 'CÓ VẤN ĐỀ'}\n")


main = kiem_tra_du_lieu

if __name__ == "__main__":
    kiem_tra_du_lieu()
