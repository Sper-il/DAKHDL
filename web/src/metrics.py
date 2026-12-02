"""Các hàm tính chỉ số đánh giá mô hình thuần NumPy (không phụ thuộc PyTorch)."""
from __future__ import annotations

import numpy as np


def tinh_ma_tran_nham_lan(nhan_that, nhan_du_doan, so_lop: int) -> np.ndarray:
    """Tính ma trận nhầm lẫn (Confusion Matrix) kích thước [so_lop, so_lop]: hàng = nhãn thật, cột = dự đoán."""
    nhan_that = np.asarray(nhan_that, dtype=np.int64)
    nhan_du_doan = np.asarray(nhan_du_doan, dtype=np.int64)
    return np.bincount(nhan_that * so_lop + nhan_du_doan, minlength=so_lop * so_lop).reshape(so_lop, so_lop)


def chi_so_tung_lop(ma_tran_cm: np.ndarray):
    """Trả về (precision, recall, f1, support) cho từng lớp cảm xúc từ ma trận nhầm lẫn `ma_tran_cm`."""
    duong_tinh_that = np.diag(ma_tran_cm).astype(np.float64)         # Số mẫu đoán đúng trên đường chéo (True Positives)
    so_mau_that = ma_tran_cm.sum(1).astype(np.float64)               # Tổng số mẫu thực tế của từng lớp (Support)
    so_mau_du_doan = ma_tran_cm.sum(0).astype(np.float64)            # Tổng số mẫu mô hình dự đoán vào từng lớp
    do_chinh_xac_prec = np.divide(duong_tinh_that, so_mau_du_doan, out=np.zeros_like(duong_tinh_that), where=so_mau_du_doan > 0)
    do_phu_rec = np.divide(duong_tinh_that, so_mau_that, out=np.zeros_like(duong_tinh_that), where=so_mau_that > 0)
    mau_so = do_chinh_xac_prec + do_phu_rec
    diem_f1 = np.divide(2 * do_chinh_xac_prec * do_phu_rec, mau_so, out=np.zeros_like(duong_tinh_that), where=mau_so > 0)
    return do_chinh_xac_prec, do_phu_rec, diem_f1, so_mau_that


def tom_tat_ket_qua(nhan_that, xac_suat, so_lop: int) -> dict:
    """Tính toàn bộ chỉ số: acc, macro_f1, bal_acc (trung bình recall), loss (NLL) và chỉ số từng lớp.
    macro_f1 và bal_acc chỉ lấy trung bình trên các lớp thực sự có mặt trong `nhan_that`.
    """
    xac_suat = np.asarray(xac_suat, dtype=np.float64)
    nhan_that = np.asarray(nhan_that, dtype=np.int64)
    nhan_du_doan = xac_suat.argmax(1)                                # Chọn lớp có xác suất cao nhất
    ma_tran_cm = tinh_ma_tran_nham_lan(nhan_that, nhan_du_doan, so_lop)
    prec, rec, f1, sup = chi_so_tung_lop(ma_tran_cm)
    lop_co_mat = sup > 0
    xac_suat_lop_dung = np.clip(xac_suat[np.arange(len(nhan_that)), nhan_that], 1e-12, 1.0)
    return {
        "acc": float((nhan_du_doan == nhan_that).mean()),
        "macro_f1": float(f1[lop_co_mat].mean()),
        "bal_acc": float(rec[lop_co_mat].mean()),
        "loss": float(-np.log(xac_suat_lop_dung).mean()),
        "cm": ma_tran_cm,
        "precision": prec, "recall": rec, "f1": f1, "support": sup.astype(int),
    }


def thong_ke_theo_nhom(nhan_that, xac_suat, danh_sach_nhom, so_lop: int) -> dict:
    """Tính kết quả tách riêng theo từng nhóm (ví dụ theo nguồn thu âm: asvp / crema / ravdess / datviet)."""
    nhan_that = np.asarray(nhan_that)
    xac_suat = np.asarray(xac_suat)
    danh_sach_nhom = np.asarray(danh_sach_nhom)
    ket_qua_nhom = {}
    for ten_nhom in sorted(set(danh_sach_nhom.tolist())):
        mat_na = danh_sach_nhom == ten_nhom
        thong_ke = tom_tat_ket_qua(nhan_that[mat_na], xac_suat[mat_na], so_lop)
        ket_qua_nhom[str(ten_nhom)] = {
            "n": int(mat_na.sum()),
            "acc": thong_ke["acc"],
            "macro_f1": thong_ke["macro_f1"],
            "bal_acc": thong_ke["bal_acc"],
        }
    return ket_qua_nhom


def ve_ma_tran_nham_lan(ma_tran_cm: np.ndarray, danh_sach_ten_lop, duong_dan_luu, tieu_de: str = "", chuan_hoa: bool = True) -> None:
    """Vẽ và lưu ảnh ma trận nhầm lẫn (Confusion Matrix) dưới dạng file PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ma_tran_cm = np.asarray(ma_tran_cm, dtype=np.float64)
    ma_tran_hien_thi = ma_tran_cm / np.clip(ma_tran_cm.sum(1, keepdims=True), 1, None) if chuan_hoa else ma_tran_cm
    so_lop = len(danh_sach_ten_lop)
    hinh, truc = plt.subplots(figsize=(1.0 * so_lop + 4, 1.0 * so_lop + 3.5))
    anh_nhiet = truc.imshow(ma_tran_hien_thi, cmap="Blues", vmin=0, vmax=1 if chuan_hoa else None)
    truc.set_xticks(range(so_lop)); truc.set_xticklabels(danh_sach_ten_lop, rotation=45, ha="right", fontsize=11)
    truc.set_yticks(range(so_lop)); truc.set_yticklabels(danh_sach_ten_lop, fontsize=11)
    truc.set_xlabel("Dự đoán", fontsize=13); truc.set_ylabel("Thật", fontsize=13)
    truc.set_title(tieu_de, fontsize=15, fontweight="bold", pad=12)
    for hang in range(so_lop):
        for cot in range(so_lop):
            chuoi_so = f"{ma_tran_hien_thi[hang, cot]:.2f}" if chuan_hoa else f"{int(ma_tran_cm[hang, cot])}"
            truc.text(cot, hang, chuoi_so, ha="center", va="center", fontsize=11, fontweight="bold",
                      color="white" if ma_tran_hien_thi[hang, cot] > 0.5 else "black")
    thanh_mau = hinh.colorbar(anh_nhiet, ax=truc, fraction=0.046)
    thanh_mau.ax.tick_params(labelsize=11)
    hinh.tight_layout()
    hinh.savefig(duong_dan_luu, dpi=150)
    plt.close(hinh)


# Bí danh tiếng Anh giữ tương thích ngược
confusion_matrix = tinh_ma_tran_nham_lan
per_class = chi_so_tung_lop
summarize = tom_tat_ket_qua
by_group = thong_ke_theo_nhom
plot_confusion = ve_ma_tran_nham_lan
