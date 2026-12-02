#!/usr/bin/env python
"""Vẽ đồ thị quá trình huấn luyện từ file log CSV của một lần chạy (cần Pandas + Matplotlib).
Cách chạy:
    python scripts/plot_logs.py --run-dir runs/face_resnet18_2026...
Tạo trong <run-dir>/plots: curves.png, grad_norm_heatmap.png, update_ratio_heatmap.png, weight_norm_heatmap.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def ve_bieu_do_nhiet(bang_tham_so, ten_cot_gia_tri, tieu_de, duong_dan_luu):
    """Vẽ biểu đồ nhiệt (heatmap thang log10) của một đại lượng tham số qua các epoch."""
    bang_xoay = bang_tham_so.pivot(index="param", columns="epoch", values=ten_cot_gia_tri)
    bang_xoay = bang_xoay.loc[bang_tham_so.drop_duplicates("param")["param"]]  # Giữ đúng thứ tự tầng trong mô hình
    du_lieu_log = np.log10(np.clip(bang_xoay.to_numpy(dtype=float), 1e-12, None))
    hinh, truc = plt.subplots(
        figsize=(max(6, 0.35 * bang_xoay.shape[1] + 4), max(4, 0.22 * bang_xoay.shape[0] + 2))
    )
    anh_nhiet = truc.imshow(du_lieu_log, aspect="auto", cmap="viridis")
    truc.set_yticks(range(len(bang_xoay.index)))
    truc.set_yticklabels(bang_xoay.index, fontsize=6)
    truc.set_xticks(range(len(bang_xoay.columns)))
    truc.set_xticklabels(bang_xoay.columns, fontsize=6)
    truc.set_xlabel("Epoch")
    truc.set_title(tieu_de + " (log10)")
    hinh.colorbar(anh_nhiet, ax=truc, fraction=0.03)
    hinh.tight_layout()
    hinh.savefig(duong_dan_luu, dpi=130)
    plt.close(hinh)


def ve_do_thi_log():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__)
    bo_phan_tich.add_argument("--run-dir", required=True, help="Thư mục run chứa epochs.csv và params.csv")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_run = Path(tham_so.run_dir)
    thu_muc_plots = thu_muc_run / "plots"
    thu_muc_plots.mkdir(exist_ok=True)

    bang_epoch = pd.read_csv(thu_muc_run / "epochs.csv")
    hinh, danh_sach_truc = plt.subplots(2, 3, figsize=(15, 8))
    danh_sach_truc = danh_sach_truc.ravel()
    danh_sach_truc[0].plot(bang_epoch["epoch"], bang_epoch["train_loss"], label="Huấn luyện")
    danh_sach_truc[0].plot(bang_epoch["epoch"], bang_epoch["val_loss"], label="Kiểm định")
    danh_sach_truc[0].set_title("Hàm mất mát (Loss)"); danh_sach_truc[0].legend()

    danh_sach_truc[1].plot(bang_epoch["epoch"], bang_epoch["train_acc"], label="Huấn luyện")
    danh_sach_truc[1].plot(bang_epoch["epoch"], bang_epoch["val_acc"], label="Kiểm định")
    danh_sach_truc[1].set_title("Độ chính xác (Accuracy)"); danh_sach_truc[1].legend()

    danh_sach_truc[2].plot(bang_epoch["epoch"], bang_epoch["val_macro_f1"], label="Macro-F1")
    danh_sach_truc[2].plot(bang_epoch["epoch"], bang_epoch["val_bal_acc"], label="Độ chính xác cân bằng")
    danh_sach_truc[2].set_title("Macro-F1 / Balanced Acc (Val)"); danh_sach_truc[2].legend()

    danh_sach_truc[3].plot(bang_epoch["epoch"], bang_epoch["lr"])
    danh_sach_truc[3].set_title("Tốc độ học (Learning Rate)")

    danh_sach_truc[4].plot(bang_epoch["epoch"], bang_epoch["grad_norm_mean"])
    danh_sach_truc[4].set_title("Norm gradient trung bình")

    danh_sach_truc[5].plot(bang_epoch["epoch"], bang_epoch["epoch_sec"])
    danh_sach_truc[5].set_title("Thời gian mỗi epoch (giây)")

    for truc in danh_sach_truc:
        truc.set_xlabel("Epoch"); truc.grid(alpha=0.3)
    hinh.tight_layout(); hinh.savefig(thu_muc_plots / "curves.png", dpi=130); plt.close(hinh)

    bang_tham_so = pd.read_csv(thu_muc_run / "params.csv")
    ve_bieu_do_nhiet(bang_tham_so, "grad_norm_mean", "Norm gradient trung bình từng tham số", thu_muc_plots / "grad_norm_heatmap.png")
    ve_bieu_do_nhiet(bang_tham_so, "update_ratio", "Tỉ lệ thay đổi ||Δw||/||w|| mỗi epoch", thu_muc_plots / "update_ratio_heatmap.png")
    ve_bieu_do_nhiet(bang_tham_so, "w_norm", "Norm trọng số", thu_muc_plots / "weight_norm_heatmap.png")
    print(f"Đã lưu đồ thị vào {thu_muc_plots}")


heatmap = ve_bieu_do_nhiet
main = ve_do_thi_log

if __name__ == "__main__":
    ve_do_thi_log()
