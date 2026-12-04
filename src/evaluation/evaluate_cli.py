#!/usr/bin/env python
"""Đánh giá lại một checkpoint tốt nhất (best.pt) trên tập val và/hoặc test.

Cách chạy (từ gốc repo):
    python -m src.evaluation.evaluate_cli --run-dir results/runs/face_resnet18_2026... --splits val test
    python -m src.evaluation.evaluate_cli --run-dir results/runs/audio_x --set data_root=/content/data
"""
import argparse
from pathlib import Path

from ..config_runtime import ap_dung_ghi_de
from ..data.datasets import dung_bo_du_lieu
from ..data.labels import lay_ten_lop
from ..models.architectures import dung_mo_hinh
from ..training.trainer_legacy import (bao_cao_cuoi, chon_thiet_bi,
                                       tai_checkpoint, tao_dataloader)


def chay_danh_gia():
    bo_phan_tich = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    bo_phan_tich.add_argument("--run-dir", required=True, help="Thư mục run chứa file best.pt")
    bo_phan_tich.add_argument("--splits", nargs="+", default=["val", "test"], help="Các tập cần đánh giá")
    bo_phan_tich.add_argument("--set", nargs="*", default=[], metavar="KHÓA=GIÁ_TRỊ", help="Ghi đè cấu hình")
    bo_phan_tich.add_argument("--out", help="Thư mục ghi kết quả (mặc định <run-dir>/eval)")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_run = Path(tham_so.run_dir)
    thiet_bi = chon_thiet_bi("auto")
    checkpoint = tai_checkpoint(thu_muc_run / "best.pt", thiet_bi)
    cau_hinh = ap_dung_ghi_de(checkpoint["cfg"], tham_so.set)
    cau_hinh["model"]["pretrained"] = False
    cau_hinh["logging"]["tensorboard"] = False
    cau_hinh["train"]["num_workers"] = int(cau_hinh["train"].get("num_workers", 0))

    danh_sach_ten_lop = lay_ten_lop(int(cau_hinh["num_classes"]))
    bo_du_lieu = dung_bo_du_lieu(
        cau_hinh, stats=(checkpoint["mean"], checkpoint["std"]), splits=tuple(tham_so.splits)
    )
    cac_loader = tao_dataloader(bo_du_lieu, cau_hinh, thiet_bi)
    mo_hinh = dung_mo_hinh(cau_hinh).to(thiet_bi)
    mo_hinh.load_state_dict(checkpoint["model"])
    dung_amp = bool(cau_hinh["train"]["amp"]) and thiet_bi.type == "cuda"
    bao_cao_cuoi(
        mo_hinh, cac_loader, bo_du_lieu, cau_hinh, danh_sach_ten_lop,
        tham_so.out or (thu_muc_run / "eval"), thiet_bi, dung_amp, splits=tuple(tham_so.splits)
    )


main = chay_danh_gia

if __name__ == "__main__":
    chay_danh_gia()
