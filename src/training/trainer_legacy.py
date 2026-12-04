"""Vòng lặp huấn luyện cho một nhánh (khuôn mặt hoặc giọng nói) với nhật ký chi tiết từng tham số."""
from __future__ import annotations

import contextlib
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from ..data import data_utils as du
from ..data.datasets import dung_bo_du_lieu
from ..data.labels import lay_ten_lop
from ..evaluation.metrics_legacy import (thong_ke_theo_nhom, tom_tat_ket_qua,
                                         ve_ma_tran_nham_lan)
from ..models.architectures import dung_mo_hinh
from .logging_utils import BoGhiNhatKyRun
from .param_tracker import BoTheoDoiThamSo


# ----------------------------------------------------------------- tiện ích thiết bị & hạt giống
def dat_hat_giong(hat_giong: int):
    """Cố định hạt giống ngẫu nhiên cho Python, NumPy và PyTorch (CPU + CUDA)."""
    random.seed(hat_giong)
    np.random.seed(hat_giong)
    torch.manual_seed(hat_giong)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(hat_giong)


def chon_thiet_bi(ten_thiet_bi: str = "auto") -> torch.device:
    """Tự động chọn thiết bị tính toán tốt nhất hiện có (CUDA -> Apple MPS -> CPU)."""
    if ten_thiet_bi != "auto":
        return torch.device(ten_thiet_bi)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ngu_canh_amp(bat_amp: bool):
    """Ngữ cảnh tự động ép kiểu float16 (AMP) trên GPU CUDA để tăng tốc huấn luyện."""
    return torch.autocast(device_type="cuda", dtype=torch.float16) if bat_amp else contextlib.nullcontext()


def tao_bo_co_dan_grad(bat_amp: bool):
    """Tạo GradScaler cho Mixed Precision (AMP) để chống tràn số dưới (underflow) của gradient float16."""
    try:
        return torch.amp.GradScaler("cuda", enabled=bat_amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=bat_amp)


def tai_checkpoint(duong_dan, thiet_bi):
    """Đọc file checkpoint (.pt) lên thiết bị đích."""
    try:
        return torch.load(duong_dan, map_location=thiet_bi, weights_only=False)
    except TypeError:  # Các bản PyTorch cũ chưa có tham số weights_only
        return torch.load(duong_dan, map_location=thiet_bi)


def tao_dataloader(bo_du_lieu, cau_hinh, thiet_bi):
    """Khởi tạo các DataLoader cho tập train (xáo trộn) và val/test (giữ nguyên thứ tự)."""
    cfg_train = cau_hinh["train"]
    kich_thuoc_lo = int(cfg_train["batch_size"])
    so_tien_trinh = int(cfg_train["num_workers"])
    bo_sinh_ngau_nhien = torch.Generator()
    bo_sinh_ngau_nhien.manual_seed(int(cau_hinh["seed"]))
    tham_so_chung = dict(
        num_workers=so_tien_trinh,
        pin_memory=(thiet_bi.type == "cuda"),
        persistent_workers=(so_tien_trinh > 0),
    )
    cac_loader = {}
    if "train" in bo_du_lieu["datasets"]:
        tap_train = bo_du_lieu["datasets"]["train"]
        cac_loader["train"] = DataLoader(
            tap_train, batch_size=kich_thuoc_lo, shuffle=True,
            drop_last=len(tap_train) > kich_thuoc_lo, generator=bo_sinh_ngau_nhien, **tham_so_chung
        )
    for tap_chia in ("val", "test"):
        if tap_chia in bo_du_lieu["datasets"]:
            cac_loader[tap_chia] = DataLoader(
                bo_du_lieu["datasets"][tap_chia], batch_size=kich_thuoc_lo * 2, shuffle=False, **tham_so_chung
            )
    return cac_loader


def tao_bo_toi_uu(mo_hinh, cfg_train):
    """Tạo bộ tối ưu (AdamW / Adam / SGD) với 2 nhóm tham số: có phạt chuẩn L2 và không phạt (bias, BatchNorm)."""
    tham_so_can_hoc = [p for p in mo_hinh.parameters() if p.requires_grad]
    nhom_co_decay = [p for p in tham_so_can_hoc if p.ndim > 1]        # Trọng số Conv/Linear: áp dụng weight decay
    nhom_khong_decay = [p for p in tham_so_can_hoc if p.ndim <= 1]    # Bias và BatchNorm: không áp dụng weight decay
    cac_nhom = [
        {"params": nhom_co_decay, "weight_decay": float(cfg_train["weight_decay"])},
        {"params": nhom_khong_decay, "weight_decay": 0.0},
    ]
    toc_do_hoc = float(cfg_train["lr"])
    if cfg_train["optimizer"] == "adamw":
        return torch.optim.AdamW(cac_nhom, lr=toc_do_hoc)
    if cfg_train["optimizer"] == "adam":
        return torch.optim.Adam(cac_nhom, lr=toc_do_hoc)
    return torch.optim.SGD(cac_nhom, lr=toc_do_hoc, momentum=0.9, nesterov=True)


def tao_lich_toc_do_hoc(bo_toi_uu, cfg_train, so_buoc_moi_epoch: int):
    """Tạo lịch điều chỉnh tốc độ học: khởi động tăng tuyến tính (Warmup) rồi hạ dần theo hàm Cosin."""
    tong_so_buoc = int(cfg_train["epochs"]) * so_buoc_moi_epoch
    so_buoc_warmup = int(round(float(cfg_train["warmup_epochs"]) * so_buoc_moi_epoch))
    ty_le_lr_toi_thieu = float(cfg_train["min_lr_ratio"])

    def he_so_nhan_lr(buoc_hien_tai):
        if so_buoc_warmup > 0 and buoc_hien_tai < so_buoc_warmup:
            return (buoc_hien_tai + 1) / so_buoc_warmup
        tien_do = min(1.0, (buoc_hien_tai - so_buoc_warmup) / max(1, tong_so_buoc - so_buoc_warmup))
        return ty_le_lr_toi_thieu + (1.0 - ty_le_lr_toi_thieu) * 0.5 * (1.0 + math.cos(math.pi * tien_do))

    return LambdaLR(bo_toi_uu, he_so_nhan_lr)


@torch.no_grad()
def du_doan(mo_hinh, bo_nap_du_lieu, thiet_bi, dung_amp=False):
    """Chạy suy luận trên toàn bộ `bo_nap_du_lieu`, trả về (xác suất softmax [N, K], nhãn thật [N])."""
    mo_hinh.eval()
    danh_sach_xac_suat, danh_sach_nhan = [], []
    for dau_vao_x, nhan_y, _ in bo_nap_du_lieu:
        dau_vao_x = dau_vao_x.to(thiet_bi, non_blocking=True)
        with ngu_canh_amp(dung_amp):
            diem_logits = mo_hinh(dau_vao_x)
        danh_sach_xac_suat.append(torch.softmax(diem_logits.float(), dim=1).cpu().numpy())
        danh_sach_nhan.append(nhan_y.numpy())
    return np.concatenate(danh_sach_xac_suat), np.concatenate(danh_sach_nhan)


# ----------------------------------------------------------------- huấn luyện 1 epoch
def huan_luyen_mot_epoch(mo_hinh, bo_nap_train, ham_mat_mat, bo_toi_uu, lich_lr, bo_co_dan, thiet_bi, cau_hinh,
                         bo_theo_doi, bo_ghi_log, so_epoch, buoc_toan_cuc, dung_amp, ghi_hist_grad):
    """Thực hiện 1 vòng lặp huấn luyện qua toàn bộ tập train."""
    cfg_train, cfg_log = cau_hinh["train"], cau_hinh["logging"]
    nguong_cat_grad = float(cfg_train["grad_clip"])
    chuan_grad_toi_da = nguong_cat_grad if nguong_cat_grad > 0 else float("inf")
    ghi_moi_so_buoc = max(1, int(cfg_log["log_every_steps"]))

    mo_hinh.train()
    tong_loss = torch.zeros((), device=thiet_bi)
    so_mau_dung = torch.zeros((), device=thiet_bi)
    tong_chuan_grad = torch.zeros((), device=thiet_bi)
    so_lan_grad_hop_le = torch.zeros((), device=thiet_bi)
    tong_so_mau = 0
    tong_so_lo = len(bo_nap_train)
    thoi_diem_bat_dau = time.time()

    for buoc_trong_epoch, (dau_vao_x, nhan_y, _) in enumerate(bo_nap_train):
        dau_vao_x = dau_vao_x.to(thiet_bi, non_blocking=True)
        nhan_y = nhan_y.to(thiet_bi, non_blocking=True)
        bo_toi_uu.zero_grad(set_to_none=True)
        with ngu_canh_amp(dung_amp):
            diem_logits = mo_hinh(dau_vao_x)
            gia_tri_loss = ham_mat_mat(diem_logits, nhan_y)

        bo_co_dan.scale(gia_tri_loss).backward()
        bo_co_dan.unscale_(bo_toi_uu)  # Đưa gradient về thang thực trước khi đo và cắt ngưỡng
        chuan_grad = torch.nn.utils.clip_grad_norm_(mo_hinh.parameters(), chuan_grad_toi_da)
        bo_theo_doi.lay_mau_gradient(buoc_toan_cuc)
        if ghi_hist_grad and buoc_trong_epoch == tong_so_lo - 1:
            bo_ghi_log.ghi_histogram_gradient(mo_hinh, so_epoch)

        bo_co_dan.step(bo_toi_uu)
        bo_co_dan.update()
        lich_lr.step()

        co_lo = nhan_y.size(0)
        tong_so_mau += co_lo
        tong_loss += gia_tri_loss.detach().float() * co_lo
        so_mau_dung += (diem_logits.detach().argmax(1) == nhan_y).sum()
        hop_le = torch.isfinite(chuan_grad)
        tong_chuan_grad += torch.where(hop_le, chuan_grad, torch.zeros_like(chuan_grad))
        so_lan_grad_hop_le += hop_le.float()

        if buoc_toan_cuc % ghi_moi_so_buoc == 0:
            bo_ghi_log.ghi_buoc({
                "global_step": buoc_toan_cuc,
                "epoch": so_epoch,
                "step": buoc_trong_epoch,
                "loss": float(gia_tri_loss.item()),
                "batch_acc": float((diem_logits.argmax(1) == nhan_y).float().mean().item()),
                "lr": float(bo_toi_uu.param_groups[0]["lr"]),
                "grad_norm": float(chuan_grad.item()),
                "loss_scale": float(bo_co_dan.get_scale()) if bo_co_dan.is_enabled() else 1.0,
            })
        buoc_toan_cuc += 1

    thoi_gian_chay = time.time() - thoi_diem_bat_dau
    ket_qua_epoch = {
        "train_loss": float(tong_loss.item() / max(1, tong_so_mau)),
        "train_acc": float(so_mau_dung.item() / max(1, tong_so_mau)),
        "grad_norm_mean": float(tong_chuan_grad.item() / max(1.0, so_lan_grad_hop_le.item())),
        "samples_per_sec": tong_so_mau / max(thoi_gian_chay, 1e-9),
    }
    return ket_qua_epoch, buoc_toan_cuc


# ----------------------------------------------------------------- báo cáo đánh giá cuối
def bao_cao_cuoi(mo_hinh, cac_loader, bo_du_lieu, cau_hinh, danh_sach_ten_lop, thu_muc_xuat, thiet_bi,
                 dung_amp, splits=("val", "test"), logger=None):
    """Đánh giá checkpoint tốt nhất trên tập val/test; lưu xác suất, ma trận nhầm lẫn và chỉ số từng lớp."""
    thu_muc_xuat = Path(thu_muc_xuat)
    thu_muc_xuat.mkdir(parents=True, exist_ok=True)
    so_lop = len(danh_sach_ten_lop)
    ham_in = logger.thong_bao if logger else print
    ket_qua_cac_tap = {}

    for tap_chia in splits:
        if tap_chia not in cac_loader:
            continue
        xac_suat, nhan_that = du_doan(mo_hinh, cac_loader[tap_chia], thiet_bi, dung_amp)
        thong_ke = tom_tat_ket_qua(nhan_that, xac_suat, so_lop)
        np.save(thu_muc_xuat / f"probs_{tap_chia}.npy", xac_suat.astype(np.float32))
        np.save(thu_muc_xuat / f"labels_{tap_chia}.npy", nhan_that.astype(np.int64))
        bang_meta = bo_du_lieu["meta"].get(tap_chia)
        muc_ket_qua = {
            "n": int(len(nhan_that)),
            "acc": thong_ke["acc"],
            "macro_f1": thong_ke["macro_f1"],
            "bal_acc": thong_ke["bal_acc"],
            "loss": thong_ke["loss"],
            "per_class": [
                {
                    "class": danh_sach_ten_lop[i],
                    "precision": float(thong_ke["precision"][i]),
                    "recall": float(thong_ke["recall"][i]),
                    "f1": float(thong_ke["f1"][i]),
                    "support": int(thong_ke["support"][i]),
                }
                for i in range(so_lop)
            ],
        }
        if bang_meta is not None and "source" in bang_meta.columns:
            nguon_thu = bang_meta["source"].astype(str).to_numpy()
            np.save(thu_muc_xuat / f"sources_{tap_chia}.npy", nguon_thu)
            muc_ket_qua["by_source"] = thong_ke_theo_nhom(nhan_that, xac_suat, nguon_thu, so_lop)

        pd.DataFrame(thong_ke["cm"], index=danh_sach_ten_lop, columns=danh_sach_ten_lop).to_csv(
            thu_muc_xuat / f"confusion_{tap_chia}.csv"
        )
        ve_ma_tran_nham_lan(
            thong_ke["cm"], danh_sach_ten_lop, thu_muc_xuat / f"confusion_{tap_chia}.png",
            tieu_de=f"{cau_hinh['branch']} - {tap_chia} (acc={thong_ke['acc']:.3f}, macro-F1={thong_ke['macro_f1']:.3f})"
        )
        ket_qua_cac_tap[tap_chia] = muc_ket_qua
        ham_in(
            f"[{tap_chia}] acc={thong_ke['acc']:.4f} macro-F1={thong_ke['macro_f1']:.4f} "
            f"bal-acc={thong_ke['bal_acc']:.4f} loss={thong_ke['loss']:.4f}"
        )
        for chi_tiet_lop in muc_ket_qua["per_class"]:
            ham_in(
                f"    {chi_tiet_lop['class']:<9} P={chi_tiet_lop['precision']:.3f} "
                f"R={chi_tiet_lop['recall']:.3f} F1={chi_tiet_lop['f1']:.3f} n={chi_tiet_lop['support']}"
            )
        for ten_nguon, gt_nguon in muc_ket_qua.get("by_source", {}).items():
            ham_in(
                f"    nguồn {ten_nguon:<8} n={gt_nguon['n']:<5} "
                f"acc={gt_nguon['acc']:.3f} macro-F1={gt_nguon['macro_f1']:.3f}"
            )
    return ket_qua_cac_tap


# ----------------------------------------------------------------- hàm huấn luyện chính (fit)
def huan_luyen(cau_hinh: dict, thu_muc_run, resume: bool = False, init_ckpt: str | None = None) -> dict:
    """Khởi tạo bộ ghi nhật ký và chạy toàn bộ quá trình huấn luyện + đánh giá cuối."""
    thu_muc_run = Path(thu_muc_run)
    bo_ghi_log = BoGhiNhatKyRun(thu_muc_run, cau_hinh, use_tensorboard=bool(cau_hinh["logging"]["tensorboard"]))
    try:
        return _chay_huan_luyen(cau_hinh, thu_muc_run, bo_ghi_log, resume, init_ckpt=init_ckpt)
    finally:
        bo_ghi_log.dong()


def _chay_huan_luyen(cau_hinh, thu_muc_run, bo_ghi_log, resume, init_ckpt=None):
    cfg_train, cfg_log = cau_hinh["train"], cau_hinh["logging"]
    so_lop = int(cau_hinh["num_classes"])
    danh_sach_ten_lop = lay_ten_lop(so_lop)
    dat_hat_giong(int(cau_hinh["seed"]))
    thiet_bi = chon_thiet_bi(cau_hinh["device"])
    dung_amp = bool(cfg_train["amp"]) and thiet_bi.type == "cuda"
    bo_ghi_log.thong_bao(f"Thiết bị: {thiet_bi} | AMP: {dung_amp} | nhánh: {cau_hinh['branch']} | số lớp: {so_lop}")
    bo_ghi_log.thong_bao("Cấu hình:\n" + yaml.safe_dump(cau_hinh, sort_keys=False, allow_unicode=True))

    bo_du_lieu = dung_bo_du_lieu(cau_hinh, log=bo_ghi_log.thong_bao)
    bo_ghi_log.ghi_json(
        "data_summary.json",
        {
            "num_classes": so_lop,
            "class_names": danh_sach_ten_lop,
            "counts": bo_du_lieu["counts"],
            "mean": bo_du_lieu["mean"],
            "std": bo_du_lieu["std"],
        },
    )
    cac_loader = tao_dataloader(bo_du_lieu, cau_hinh, thiet_bi)

    mo_hinh = dung_mo_hinh(cau_hinh).to(thiet_bi)
    tong_tham_so = sum(p.numel() for p in mo_hinh.parameters())
    tham_so_hoc_duoc = sum(p.numel() for p in mo_hinh.parameters() if p.requires_grad)
    (thu_muc_run / "model.txt").write_text(
        f"{mo_hinh}\n\nTổng tham số: {tong_tham_so:,} | huấn luyện được: {tham_so_hoc_duoc:,}\n",
        encoding="utf-8",
    )
    bo_ghi_log.thong_bao(f"Mô hình: {tong_tham_so:,} tham số ({tham_so_hoc_duoc:,} huấn luyện được)")
    if cau_hinh["branch"] == "face" and cau_hinh["model"]["pretrained"] and not getattr(mo_hinh, "pretrained_loaded", False):
        bo_ghi_log.thong_bao("CẢNH BÁO: không tải được trọng số ImageNet -> train từ khởi tạo ngẫu nhiên.")

    trong_so_lop = du.tinh_trong_so_lop(bo_du_lieu["counts"]["train"], cfg_train["class_weight"])
    bo_ghi_log.thong_bao(
        "Trọng số lớp (" + cfg_train["class_weight"] + "): "
        + ", ".join(f"{ten}={ts:.2f}" for ten, ts in zip(danh_sach_ten_lop, trong_so_lop))
    )
    ham_mat_mat = nn.CrossEntropyLoss(
        weight=torch.tensor(trong_so_lop, device=thiet_bi),
        label_smoothing=float(cfg_train["label_smoothing"]),
    )
    bo_toi_uu = tao_bo_toi_uu(mo_hinh, cfg_train)
    lich_lr = tao_lich_toc_do_hoc(bo_toi_uu, cfg_train, len(cac_loader["train"]))
    bo_co_dan = tao_bo_co_dan_grad(dung_amp)

    epoch_bat_dau, ky_luc_tot_nhat, so_epoch_khong_tang, buoc_toan_cuc = 1, None, 0, 0
    duong_dan_last = thu_muc_run / "last.pt"
    if resume and duong_dan_last.exists():
        checkpoint = tai_checkpoint(duong_dan_last, thiet_bi)
        mo_hinh.load_state_dict(checkpoint["model"])
        bo_toi_uu.load_state_dict(checkpoint["optimizer"])
        lich_lr.load_state_dict(checkpoint["scheduler"])
        bo_co_dan.load_state_dict(checkpoint["scaler"])
        epoch_bat_dau = checkpoint["epoch"] + 1
        ky_luc_tot_nhat = checkpoint["best"]
        so_epoch_khong_tang = checkpoint["bad"]
        buoc_toan_cuc = checkpoint["global_step"]
        bo_ghi_log.thong_bao(f"Tiếp tục từ epoch {epoch_bat_dau} (đã có best = {ky_luc_tot_nhat})")
    elif init_ckpt:
        checkpoint = tai_checkpoint(init_ckpt, thiet_bi)
        trang_thai_nguon = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        trang_thai_hien_tai = mo_hinh.state_dict()
        tensor_khop = {
            k: v for k, v in trang_thai_nguon.items()
            if k in trang_thai_hien_tai and v.shape == trang_thai_hien_tai[k].shape
        }
        tensor_bo_qua = [k for k in trang_thai_hien_tai if k not in tensor_khop]
        trang_thai_hien_tai.update(tensor_khop)
        mo_hinh.load_state_dict(trang_thai_hien_tai)
        bo_ghi_log.thong_bao(
            f"Fine-tune từ {init_ckpt}: nạp {len(tensor_khop)}/{len(trang_thai_hien_tai)} tensor khớp kích thước"
            + (f" (khởi tạo mới: {tensor_bo_qua})" if tensor_bo_qua else "")
        )

    bo_theo_doi = BoTheoDoiThamSo(mo_hinh, cfg_log["param_every_steps"])

    thuoc_do_dung = cfg_train["early_stop_metric"]
    che_do_cuc_tieu = thuoc_do_dung.endswith("loss")
    chu_ky_hist = int(cfg_log["hist_every_epochs"])
    tong_so_epoch = int(cfg_train["epochs"])
    kien_nhan_toi_da = int(cfg_train["early_stop_patience"])

    for so_epoch in range(epoch_bat_dau, tong_so_epoch + 1):
        thoi_diem_dau_epoch = time.time()
        ghi_hist_grad = chu_ky_hist > 0 and (so_epoch % chu_ky_hist == 0 or so_epoch == 1)
        thong_ke_train, buoc_toan_cuc = huan_luyen_mot_epoch(
            mo_hinh, cac_loader["train"], ham_mat_mat, bo_toi_uu, lich_lr, bo_co_dan,
            thiet_bi, cau_hinh, bo_theo_doi, bo_ghi_log, so_epoch, buoc_toan_cuc, dung_amp, ghi_hist_grad
        )
        xac_suat_val, nhan_val = du_doan(mo_hinh, cac_loader["val"], thiet_bi, dung_amp)
        tom_tat_val = tom_tat_ket_qua(nhan_val, xac_suat_val, so_lop)
        chi_so_val = {
            "val_loss": tom_tat_val["loss"],
            "val_acc": tom_tat_val["acc"],
            "val_macro_f1": tom_tat_val["macro_f1"],
            "val_bal_acc": tom_tat_val["bal_acc"],
        }
        dong_epoch = {
            "epoch": so_epoch,
            "lr": float(bo_toi_uu.param_groups[0]["lr"]),
            **thong_ke_train,
            **chi_so_val,
            "epoch_sec": time.time() - thoi_diem_dau_epoch,
        }
        bo_ghi_log.ghi_epoch(dong_epoch)
        bo_ghi_log.ghi_tung_lop(
            so_epoch, danh_sach_ten_lop,
            tom_tat_val["precision"], tom_tat_val["recall"], tom_tat_val["f1"], tom_tat_val["support"]
        )
        bo_ghi_log.ghi_tham_so(bo_theo_doi.dong_thong_ke_epoch(so_epoch))
        if ghi_hist_grad:
            bo_ghi_log.ghi_histogram_trong_so(mo_hinh, so_epoch)

        diem_hien_tai = chi_so_val[thuoc_do_dung]
        co_cai_thien = (
            ky_luc_tot_nhat is None
            or (diem_hien_tai < ky_luc_tot_nhat["score"] if che_do_cuc_tieu else diem_hien_tai > ky_luc_tot_nhat["score"])
        )
        if co_cai_thien:
            ky_luc_tot_nhat = {"score": float(diem_hien_tai), "epoch": so_epoch, "val": chi_so_val}
            so_epoch_khong_tang = 0
            torch.save(
                {
                    "model": mo_hinh.state_dict(),
                    "cfg": cau_hinh,
                    "epoch": so_epoch,
                    "val": chi_so_val,
                    "mean": bo_du_lieu["mean"],
                    "std": bo_du_lieu["std"],
                    "class_names": danh_sach_ten_lop,
                    "num_classes": so_lop,
                },
                thu_muc_run / "best.pt",
            )
        else:
            so_epoch_khong_tang += 1

        torch.save(
            {
                "model": mo_hinh.state_dict(),
                "optimizer": bo_toi_uu.state_dict(),
                "scheduler": lich_lr.state_dict(),
                "scaler": bo_co_dan.state_dict(),
                "epoch": so_epoch,
                "best": ky_luc_tot_nhat,
                "bad": so_epoch_khong_tang,
                "global_step": buoc_toan_cuc,
                "cfg": cau_hinh,
            },
            duong_dan_last,
        )
        bo_ghi_log.thong_bao(
            f"Epoch {so_epoch:03d}/{tong_so_epoch} | lr {dong_epoch['lr']:.2e} | "
            f"train loss {thong_ke_train['train_loss']:.4f} acc {thong_ke_train['train_acc']:.4f} | "
            f"val loss {chi_so_val['val_loss']:.4f} acc {chi_so_val['val_acc']:.4f} "
            f"macroF1 {chi_so_val['val_macro_f1']:.4f} | |grad| {thong_ke_train['grad_norm_mean']:.3f} | "
            f"{dong_epoch['epoch_sec']:.1f}s{'  *tốt nhất*' if co_cai_thien else ''}"
        )
        if so_epoch_khong_tang >= kien_nhan_toi_da:
            bo_ghi_log.thong_bao(f"Dừng sớm: {kien_nhan_toi_da} epoch liên tiếp không cải thiện {thuoc_do_dung}.")
            break

    bo_ghi_log.thong_bao(
        f"Tải checkpoint tốt nhất (epoch {ky_luc_tot_nhat['epoch']}, "
        f"{thuoc_do_dung}={ky_luc_tot_nhat['score']:.4f}) để đánh giá cuối."
    )
    checkpoint_tot_nhat = tai_checkpoint(thu_muc_run / "best.pt", thiet_bi)
    mo_hinh.load_state_dict(checkpoint_tot_nhat["model"])
    ket_qua_danh_gia = bao_cao_cuoi(
        mo_hinh, cac_loader, bo_du_lieu, cau_hinh, danh_sach_ten_lop,
        thu_muc_run, thiet_bi, dung_amp, logger=bo_ghi_log
    )
    ket_qua_tong = {
        "run_dir": str(thu_muc_run),
        "branch": cau_hinh["branch"],
        "num_classes": so_lop,
        "class_names": danh_sach_ten_lop,
        "best_epoch": ky_luc_tot_nhat["epoch"],
        "best_val": ky_luc_tot_nhat["val"],
        "splits": ket_qua_danh_gia,
    }
    bo_ghi_log.ghi_json("results.json", ket_qua_tong)
    bo_ghi_log.thong_bao(f"Xong. Kết quả: {thu_muc_run / 'results.json'}")
    return ket_qua_tong


# Bí danh tiếng Anh giữ tương thích ngược
set_seed = dat_hat_giong
pick_device = chon_thiet_bi
amp_context = ngu_canh_amp
make_scaler = tao_bo_co_dan_grad
load_ckpt = tai_checkpoint
make_loaders = tao_dataloader
make_optimizer = tao_bo_toi_uu
make_scheduler = tao_lich_toc_do_hoc
predict = du_doan
train_one_epoch = huan_luyen_mot_epoch
final_report = bao_cao_cuoi
fit = huan_luyen
_fit = _chay_huan_luyen
