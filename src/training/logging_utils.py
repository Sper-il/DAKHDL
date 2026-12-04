"""Ghi nhật ký huấn luyện chi tiết: train.log (văn bản), các file CSV thống kê, và TensorBoard.

Các file được tạo trong thư mục run:
  train.log            nhật ký văn bản có dấu thời gian
  config.yaml          cấu hình đầy đủ đã dùng
  env.json             phiên bản Python/Torch/CUDA, tên GPU
  data_summary.json    số mẫu từng lớp ở mỗi split, mean/std chuẩn hóa
  model.txt            cấu trúc mô hình + số tham số
  steps.csv            mỗi N bước: loss, acc, lr, norm gradient tổng, loss scale
  epochs.csv           mỗi epoch: loss/acc/macro-F1 của train & val, lr, thời gian
  per_class.csv        mỗi epoch: precision/recall/F1/support từng lớp (val)
  params.csv           mỗi epoch, mỗi tensor tham số: norm/mean/std/min/max, mức thay đổi (update_ratio)
  tb/                  TensorBoard (scalar + histogram trọng số/gradient)
"""
from __future__ import annotations

import csv
import json
import logging
import platform
import sys
from pathlib import Path

from ..config_runtime import luu_cau_hinh


class NhatKyCsv:
    """Bộ ghi file CSV tự động tạo dòng tiêu đề ở lần ghi đầu tiên và nối tiếp khi resume."""

    def __init__(self, duong_dan):
        self.path = Path(duong_dan)
        self.fields = None
        if self.path.exists() and self.path.stat().st_size > 0:  # Tiếp tục lần chạy cũ (resume)
            with open(self.path, "r", encoding="utf-8") as tep:
                self.fields = next(csv.reader(tep))

    def ghi_dong(self, dong_du_lieu: dict):
        """Ghi thêm một dòng từ điển `dong_du_lieu` vào cuối file CSV."""
        la_file_moi = self.fields is None
        if la_file_moi:
            self.fields = list(dong_du_lieu.keys())
        with open(self.path, "a", newline="", encoding="utf-8") as tep:
            bo_ghi = csv.writer(tep, lineterminator="\n")
            if la_file_moi:
                bo_ghi.writerow(self.fields)
            bo_ghi.writerow([dong_du_lieu.get(cot, "") for cot in self.fields])

    write = ghi_dong  # Bí danh giữ tương thích ngược


class BoGhiNhatKyRun:
    """Quản lý toàn bộ nhật ký văn bản, CSV và TensorBoard cho một lần chạy huấn luyện."""

    def __init__(self, thu_muc_run, cau_hinh: dict, use_tensorboard: bool = True):
        self.dir = Path(thu_muc_run)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cau_hinh
        self.log = logging.getLogger(f"emotion.{self.dir.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        if not self.log.handlers:
            dinh_dang = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
            bo_ghi_file = logging.FileHandler(self.dir / "train.log", encoding="utf-8")
            bo_ghi_file.setFormatter(dinh_dang)
            bo_ghi_man_hinh = logging.StreamHandler(sys.stdout)
            bo_ghi_man_hinh.setFormatter(dinh_dang)
            self.log.addHandler(bo_ghi_file)
            self.log.addHandler(bo_ghi_man_hinh)

        self.steps = NhatKyCsv(self.dir / "steps.csv")
        self.epochs = NhatKyCsv(self.dir / "epochs.csv")
        self.per_class = NhatKyCsv(self.dir / "per_class.csv")
        self.params = NhatKyCsv(self.dir / "params.csv")
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.dir / "tb"))
            except Exception as loi:
                self.thong_bao(f"TensorBoard không dùng được ({type(loi).__name__}: {loi}); vẫn ghi CSV.")
        luu_cau_hinh(cau_hinh, self.dir / "config.yaml")
        self._ghi_thong_tin_moi_truong()

    # ------------------------------------------------------------- tiện ích
    def thong_bao(self, thong_diep: str):
        """Ghi một dòng thông báo ra màn hình và vào file train.log."""
        self.log.info(thong_diep)

    def ghi_json(self, ten_file: str, doi_tuong):
        """Lưu đối tượng Python thành file JSON định dạng đẹp (UTF-8)."""
        with open(self.dir / ten_file, "w", encoding="utf-8") as tep:
            json.dump(doi_tuong, tep, indent=2, ensure_ascii=False)

    def _ghi_thong_tin_moi_truong(self):
        """Thu thập thông tin phiên bản Python, hệ điều hành, PyTorch, CUDA và tên GPU vào env.json."""
        thong_tin = {"python": sys.version.split()[0], "platform": platform.platform()}
        try:
            import numpy, pandas
            thong_tin["numpy"], thong_tin["pandas"] = numpy.__version__, pandas.__version__
        except Exception:
            pass
        try:
            import torch, torchvision
            thong_tin["torch"], thong_tin["torchvision"] = torch.__version__, torchvision.__version__
            thong_tin["cuda_available"] = bool(torch.cuda.is_available())
            if torch.cuda.is_available():
                thong_tin["gpu"] = torch.cuda.get_device_name(0)
                thong_tin["cuda"] = torch.version.cuda
        except Exception:
            pass
        self.ghi_json("env.json", thong_tin)

    # ------------------------------------------------------------- ghi log
    def ghi_buoc(self, dong: dict):
        """Ghi thông số của một bước huấn luyện vào steps.csv và TensorBoard."""
        self.steps.ghi_dong(dong)
        if self.writer is not None:
            buoc = int(dong["global_step"])
            for khoa, gia_tri in dong.items():
                if khoa not in ("global_step", "epoch", "step") and isinstance(gia_tri, (int, float)):
                    self.writer.add_scalar(f"step/{khoa}", gia_tri, buoc)

    def ghi_epoch(self, dong: dict):
        """Ghi thông số tổng kết của một epoch vào epochs.csv và TensorBoard."""
        self.epochs.ghi_dong(dong)
        if self.writer is not None:
            so_epoch = int(dong["epoch"])
            for khoa, gia_tri in dong.items():
                if khoa != "epoch" and isinstance(gia_tri, (int, float)):
                    self.writer.add_scalar(f"epoch/{khoa}", gia_tri, so_epoch)

    def ghi_tung_lop(self, so_epoch: int, danh_sach_ten, prec, rec, f1, support):
        """Ghi chỉ số Precision/Recall/F1/Support của từng lớp cảm xúc vào per_class.csv."""
        for chi_so, ten_lop in enumerate(danh_sach_ten):
            self.per_class.ghi_dong({
                "epoch": so_epoch, "class_id": chi_so, "class": ten_lop,
                "precision": float(prec[chi_so]), "recall": float(rec[chi_so]),
                "f1": float(f1[chi_so]), "support": int(support[chi_so]),
            })
            if self.writer is not None:
                self.writer.add_scalar(f"val_f1/{ten_lop}", float(f1[chi_so]), so_epoch)
                self.writer.add_scalar(f"val_recall/{ten_lop}", float(rec[chi_so]), so_epoch)

    def ghi_tham_so(self, danh_sach_dong):
        """Ghi thống kê biến thiên của từng tensor tham số vào params.csv và TensorBoard."""
        for dong in danh_sach_dong:
            self.params.ghi_dong(dong)
            if self.writer is not None:
                nhan_tb = dong["param"].replace(".", "/")
                so_epoch = int(dong["epoch"])
                self.writer.add_scalar(f"w_norm/{nhan_tb}", dong["w_norm"], so_epoch)
                self.writer.add_scalar(f"update_ratio/{nhan_tb}", dong["update_ratio"], so_epoch)
                self.writer.add_scalar(f"grad_norm/{nhan_tb}", dong["grad_norm_mean"], so_epoch)

    def ghi_histogram_trong_so(self, mo_hinh, so_epoch: int):
        """Ghi phân bố histogram của các trọng số mô hình lên TensorBoard."""
        if self.writer is None:
            return
        for ten, tham_so in mo_hinh.named_parameters():
            self.writer.add_histogram(f"weights/{ten.replace('.', '/')}", tham_so.detach().float().cpu(), so_epoch)

    def ghi_histogram_gradient(self, mo_hinh, so_epoch: int):
        """Ghi phân bố histogram của các gradient lên TensorBoard."""
        if self.writer is None:
            return
        for ten, tham_so in mo_hinh.named_parameters():
            if tham_so.grad is not None:
                self.writer.add_histogram(f"grads/{ten.replace('.', '/')}", tham_so.grad.detach().float().cpu(), so_epoch)

    def dong(self):
        """Đóng và giải phóng toàn bộ file log cũng như TensorBoard writer."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
        for bo_xu_ly in list(self.log.handlers):
            bo_xu_ly.flush()
            bo_xu_ly.close()
            self.log.removeHandler(bo_xu_ly)

    # Bí danh phương thức tiếng Anh giữ tương thích ngược
    info = thong_bao
    write_json = ghi_json
    _write_env = _ghi_thong_tin_moi_truong
    log_step = ghi_buoc
    log_epoch = ghi_epoch
    log_per_class = ghi_tung_lop
    log_params = ghi_tham_so
    log_weight_hists = ghi_histogram_trong_so
    log_grad_hists = ghi_histogram_gradient
    close = dong


# Bí danh lớp tiếng Anh giữ tương thích ngược
CsvLog = NhatKyCsv
RunLogger = BoGhiNhatKyRun
