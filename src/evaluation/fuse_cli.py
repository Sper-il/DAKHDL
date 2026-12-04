#!/usr/bin/env python
"""Đánh giá kết hợp đa phương thức (Late Fusion: khuôn mặt + giọng nói) từ xác suất đã lưu (chỉ cần NumPy).

Vì ảnh mặt và âm thanh KHÔNG thuộc cùng một video clip gốc, ta ghép cặp ngẫu nhiên một mẫu mặt và một mẫu
tiếng CÙNG NHÃN CẢM XÚC (lặp qua nhiều hạt giống ngẫu nhiên). Trọng số kết hợp chọn trên tập val, báo cáo trên test:
    python -m src.evaluation.fuse_cli --face-run results/runs/face_... --audio-run results/runs/audio_... --method geometric
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

import numpy as np

from ..data.labels import lay_ten_lop
from .metrics_legacy import tom_tat_ket_qua

GHI_CHU_HAN_CHE = (
    "LƯU Ý HẠN CHẾ: mặt và tiếng đến từ các bộ data khác nhau nên cặp được ghép nhân tạo theo nhãn. "
    "Hai nhánh mắc lỗi ĐỘC LẬP, vì vậy lợi ích của fusion ở đây có thể cao hơn so với data thật "
    "(cùng một người, lỗi thường tương quan). Hãy ghi rõ điều này trong báo cáo."
)
NOTE = GHI_CHU_HAN_CHE


def tai_xac_suat_run(thu_muc_run):
    """Đọc các mảng probs_{val,test}.npy và labels_{val,test}.npy từ thư mục kết quả `thu_muc_run`."""
    thu_muc = Path(thu_muc_run)
    return {
        tap: (np.load(thu_muc / f"probs_{tap}.npy"), np.load(thu_muc / f"labels_{tap}.npy"))
        for tap in ("val", "test")
    }


def tao_cap_cung_nhan(nhan_mat, nhan_tieng, bo_ngau_nhien):
    """Với mỗi lớp xuất hiện ở cả 2 nhánh, lấy ngẫu nhiên không lặp n = min(số mẫu mặt, số mẫu tiếng) cặp."""
    chi_so_mat, chi_so_tieng = [], []
    for lop in np.intersect1d(np.unique(nhan_mat), np.unique(nhan_tieng)):
        ds_mat, ds_tieng = np.where(nhan_mat == lop)[0], np.where(nhan_tieng == lop)[0]
        so_cap = min(len(ds_mat), len(ds_tieng))
        chi_so_mat.append(bo_ngau_nhien.choice(ds_mat, so_cap, replace=False))
        chi_so_tieng.append(bo_ngau_nhien.choice(ds_tieng, so_cap, replace=False))
    return np.concatenate(chi_so_mat), np.concatenate(chi_so_tieng)


def ket_hop_xac_suat(xac_suat_mat, xac_suat_tieng, trong_so_mat, phuong_phap):
    """Kết hợp hai phân bố xác suất bằng trung bình cộng ('arithmetic') hoặc trung bình nhân ('geometric')."""
    if phuong_phap == "arithmetic":
        return trong_so_mat * xac_suat_mat + (1 - trong_so_mat) * xac_suat_tieng
    log_xac_suat = (
        trong_so_mat * np.log(np.clip(xac_suat_mat, 1e-9, 1))
        + (1 - trong_so_mat) * np.log(np.clip(xac_suat_tieng, 1e-9, 1))
    )
    log_xac_suat -= log_xac_suat.max(1, keepdims=True)
    xac_suat = np.exp(log_xac_suat)
    return xac_suat / xac_suat.sum(1, keepdims=True)


def danh_gia_tren_luoi_trong_so(du_lieu_mat, du_lieu_tieng, danh_sach_trong_so, phuong_phap, so_seed, seed_goc, so_lop):
    """Trả về mảng acc, macro_f1 kích thước [so_trong_so, so_seed] và f1 từng lớp [so_trong_so, so_seed, so_lop]."""
    (xs_mat, nhan_mat), (xs_tieng, nhan_tieng) = du_lieu_mat, du_lieu_tieng
    mang_acc = np.zeros((len(danh_sach_trong_so), so_seed))
    mang_f1 = np.zeros((len(danh_sach_trong_so), so_seed))
    mang_f1_lop = np.zeros((len(danh_sach_trong_so), so_seed, so_lop))
    for chi_so_seed in range(so_seed):
        bo_ngau_nhien = np.random.default_rng(seed_goc + chi_so_seed)
        idx_mat, idx_tieng = tao_cap_cung_nhan(nhan_mat, nhan_tieng, bo_ngau_nhien)
        nhan_chung = nhan_mat[idx_mat]
        for vi_tri_w, trong_so in enumerate(danh_sach_trong_so):
            xs_gop = ket_hop_xac_suat(xs_mat[idx_mat], xs_tieng[idx_tieng], trong_so, phuong_phap)
            thong_ke = tom_tat_ket_qua(nhan_chung, xs_gop, so_lop)
            mang_acc[vi_tri_w, chi_so_seed] = thong_ke["acc"]
            mang_f1[vi_tri_w, chi_so_seed] = thong_ke["macro_f1"]
            mang_f1_lop[vi_tri_w, chi_so_seed] = thong_ke["f1"]
    return mang_acc, mang_f1, mang_f1_lop


def chay_fusion():
    bo_phan_tich = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    bo_phan_tich.add_argument("--face-run", required=True, help="Thư mục run của nhánh khuôn mặt")
    bo_phan_tich.add_argument("--audio-run", required=True, help="Thư mục run của nhánh giọng nói")
    bo_phan_tich.add_argument("--method", choices=["arithmetic", "geometric"], default="arithmetic",
                              help="Phương pháp kết hợp xác suất: trung bình cộng hoặc trung bình nhân")
    bo_phan_tich.add_argument("--seeds", type=int, default=20, help="Số lần lấy mẫu ghép cặp ngẫu nhiên")
    bo_phan_tich.add_argument("--seed", type=int, default=0, help="Hạt giống ngẫu nhiên cơ sở")
    bo_phan_tich.add_argument("--out", help="Thư mục ghi kết quả (mặc định <audio-run>/../fusion_<thời gian>)")
    tham_so = bo_phan_tich.parse_args()

    du_lieu_mat = tai_xac_suat_run(tham_so.face_run)
    du_lieu_tieng = tai_xac_suat_run(tham_so.audio_run)
    so_lop = du_lieu_mat["val"][0].shape[1]
    if du_lieu_tieng["val"][0].shape[1] != so_lop:
        raise SystemExit(f"Số lớp khác nhau: mặt {so_lop}, tiếng {du_lieu_tieng['val'][0].shape[1]}")
    danh_sach_ten_lop = lay_ten_lop(so_lop)
    luoi_trong_so = np.round(np.arange(0.0, 1.0001, 0.1), 2)  # Trọng số của nhánh KHUÔN MẶT (0.0 -> 1.0)

    val_acc, val_f1, _ = danh_gia_tren_luoi_trong_so(
        du_lieu_mat["val"], du_lieu_tieng["val"], luoi_trong_so, tham_so.method, tham_so.seeds, tham_so.seed, so_lop
    )
    vi_tri_tot_nhat = int(np.argmax(val_f1.mean(1)))
    trong_so_tot_nhat = float(luoi_trong_so[vi_tri_tot_nhat])
    test_acc, test_f1, test_f1_lop = danh_gia_tren_luoi_trong_so(
        du_lieu_mat["test"], du_lieu_tieng["test"], luoi_trong_so,
        tham_so.method, tham_so.seeds, tham_so.seed + 1000, so_lop
    )

    def tao_dong_ket_qua(ten_cau_hinh, vi_tri_k):
        return {
            "setting": ten_cau_hinh,
            "w_face": float(luoi_trong_so[vi_tri_k]),
            "acc_mean": float(test_acc[vi_tri_k].mean()),
            "acc_std": float(test_acc[vi_tri_k].std()),
            "macro_f1_mean": float(test_f1[vi_tri_k].mean()),
            "macro_f1_std": float(test_f1[vi_tri_k].std()),
            "f1_per_class": {danh_sach_ten_lop[c]: float(test_f1_lop[vi_tri_k, :, c].mean()) for c in range(so_lop)},
        }

    idx_chi_mat = int(np.argmax(luoi_trong_so))
    idx_chi_tieng = int(np.argmin(luoi_trong_so))
    idx_can_bang = int(np.argmin(abs(luoi_trong_so - 0.5)))
    cac_dong_bao_cao = [
        tao_dong_ket_qua("chỉ mặt", idx_chi_mat),
        tao_dong_ket_qua("chỉ tiếng", idx_chi_tieng),
        tao_dong_ket_qua("fusion w=0.5", idx_can_bang),
        tao_dong_ket_qua(f"fusion w={trong_so_tot_nhat} (chọn trên val)", vi_tri_tot_nhat),
    ]

    thu_muc_xuat = (
        Path(tham_so.out) if tham_so.out
        else Path(tham_so.audio_run).parent / f"fusion_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    )
    thu_muc_xuat.mkdir(parents=True, exist_ok=True)
    with open(thu_muc_xuat / "fusion_curve.csv", "w", newline="", encoding="utf-8") as tep_csv:
        bo_ghi = csv.writer(tep_csv, lineterminator="\n")
        bo_ghi.writerow([
            "w_face", "val_macro_f1_mean", "val_macro_f1_std", "val_acc_mean",
            "test_macro_f1_mean", "test_macro_f1_std", "test_acc_mean",
        ])
        for vi_tri_k, trong_so in enumerate(luoi_trong_so):
            bo_ghi.writerow([
                trong_so, val_f1[vi_tri_k].mean(), val_f1[vi_tri_k].std(), val_acc[vi_tri_k].mean(),
                test_f1[vi_tri_k].mean(), test_f1[vi_tri_k].std(), test_acc[vi_tri_k].mean(),
            ])

    ket_qua_json = {
        "method": tham_so.method,
        "seeds": tham_so.seeds,
        "w_face_best_on_val": trong_so_tot_nhat,
        "rows": cac_dong_bao_cao,
        "note": GHI_CHU_HAN_CHE,
    }
    with open(thu_muc_xuat / "fusion_results.json", "w", encoding="utf-8") as tep_json:
        json.dump(ket_qua_json, tep_json, indent=2, ensure_ascii=False)

    print(f"\nFusion ({tham_so.method}), {tham_so.seeds} lần ghép cặp ngẫu nhiên, test:")
    print(f"{'cấu hình':<34}{'acc':>16}{'macro-F1':>18}")
    for dong in cac_dong_bao_cao:
        print(
            f"{dong['setting']:<34}{dong['acc_mean']:>9.4f}±{dong['acc_std']:.4f}"
            f"{dong['macro_f1_mean']:>11.4f}±{dong['macro_f1_std']:.4f}"
        )
    print("\n" + GHI_CHU_HAN_CHE)
    print(f"Đã lưu: {thu_muc_xuat}")


# Bí danh tiếng Anh giữ tương thích ngược
load_run = tai_xac_suat_run
make_pairs = tao_cap_cung_nhan
fuse = ket_hop_xac_suat
evaluate = danh_gia_tren_luoi_trong_so
main = chay_fusion

if __name__ == "__main__":
    chay_fusion()
