#!/usr/bin/env python
"""Gộp bộ audio 7 lớp gốc (CREMA-D, RAVDESS, ASVP-ESD) với DataViet (đã chuẩn bị)
thành một bộ audio 7 lớp chung để fine-tune (Cách A: giữ đủ 7 cảm xúc + giỏi tiếng Việt).

Trên Colab (sau khi giải nén data.zip -> /content/data và data_datviet.zip -> /content/data_datviet):
    python scripts/merge_datviet_7c.py --base-root /content/data --datviet-root /content/data_datviet --out /content/data_merged
"""
import argparse
import csv
from pathlib import Path

# Ánh xạ nhãn DataViet 4 lớp (0:angry, 1:happy, 2:sad, 3:neutral) -> 7 lớp chuẩn (0:angry, 3:happy, 4:sad, 6:neutral)
ANH_XA_4_SANG_7 = {0: 0, 1: 3, 2: 4, 3: 6}
MAP_4_TO_7 = ANH_XA_4_SANG_7


def tim_thu_muc_splits(thu_muc_goc: Path) -> Path:
    """Tìm thư mục con `data/splits` hoặc `splits` bên trong `thu_muc_goc`."""
    for ung_vien in (thu_muc_goc / "data" / "splits", thu_muc_goc / "splits"):
        if ung_vien.is_dir():
            return ung_vien
    raise FileNotFoundError(f"Không thấy thư mục splits trong {thu_muc_goc}")


def lay_duong_dan_mel_tuyet_doi(thu_muc_goc: Path, duong_dan_tuong_doi: str) -> str:
    """Chuyển đường dẫn tương đối của file .npy thành đường dẫn tuyệt đối tồn tại trên đĩa."""
    duong_dan_tuong_doi = duong_dan_tuong_doi.replace("\\", "/")
    for ung_vien in (thu_muc_goc / duong_dan_tuong_doi, thu_muc_goc / "data" / duong_dan_tuong_doi):
        if ung_vien.is_file():
            return str(ung_vien.resolve())
    raise FileNotFoundError(f"Không tìm thấy {duong_dan_tuong_doi} dưới {thu_muc_goc}")


def gop_bo_du_lieu_7_lop():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bo_phan_tich.add_argument("--base-root", required=True, help="Thư mục data 7 lớp gốc (chứa data/splits)")
    bo_phan_tich.add_argument("--datviet-root", required=True, help="Thư mục data_datviet (sau khi giải nén data_datviet.zip)")
    bo_phan_tich.add_argument("--out", required=True, help="Thư mục đầu ra cho CSV gộp")
    tham_so = bo_phan_tich.parse_args()

    goc_7_lop = Path(tham_so.base_root)
    goc_datviet = Path(tham_so.datviet_root)
    splits_7_lop = tim_thu_muc_splits(goc_7_lop)
    splits_datviet = tim_thu_muc_splits(goc_datviet)

    thu_muc_splits_xuat = Path(tham_so.out) / "data" / "splits"
    thu_muc_splits_xuat.mkdir(parents=True, exist_ok=True)

    for ten_tap in ("train", "val", "test"):
        danh_sach_dong_gop = []
        # 1. Đọc dữ liệu 7 lớp gốc
        with open(splits_7_lop / f"audio_{ten_tap}_proc.csv", newline="", encoding="utf-8") as tep_goc:
            for dong in csv.DictReader(tep_goc):
                nhan = int(dong["label"])
                if nhan >= 7:
                    continue
                danh_sach_dong_gop.append([
                    lay_duong_dan_mel_tuyet_doi(goc_7_lop, dong["mel_path"]),
                    nhan,
                    dong.get("speaker", ""),
                    dong.get("source", "base"),
                ])

        # 2. Đọc DataViet và ánh xạ nhãn 4 -> 7
        so_mau_datviet = 0
        with open(splits_datviet / f"audio_{ten_tap}_proc.csv", newline="", encoding="utf-8") as tep_dv:
            for dong in csv.DictReader(tep_dv):
                nhan_4 = int(dong["label"])
                if nhan_4 not in ANH_XA_4_SANG_7:
                    continue
                danh_sach_dong_gop.append([
                    lay_duong_dan_mel_tuyet_doi(goc_datviet, dong["mel_path"]),
                    ANH_XA_4_SANG_7[nhan_4],
                    dong.get("speaker", ""),
                    dong.get("source", "datviet"),
                ])
                so_mau_datviet += 1

        file_csv_xuat = thu_muc_splits_xuat / f"audio_{ten_tap}_proc.csv"
        with open(file_csv_xuat, "w", newline="", encoding="utf-8") as tep_out:
            bo_ghi = csv.writer(tep_out, lineterminator="\n")
            bo_ghi.writerow(["mel_path", "label", "speaker", "source"])
            bo_ghi.writerows(danh_sach_dong_gop)
        print(f"[{ten_tap}] Đã gộp {len(danh_sach_dong_gop)} mẫu (gồm {so_mau_datviet} mẫu DataViet) -> {file_csv_xuat}")


find_splits = tim_thu_muc_splits
resolve_mel_abs = lay_duong_dan_mel_tuyet_doi
main = gop_bo_du_lieu_7_lop

if __name__ == "__main__":
    gop_bo_du_lieu_7_lop()
