"""Đọc cấu hình YAML, gộp với giá trị mặc định, và ghi đè bằng tham số --set khoa.con=gia_tri."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

# Từ điển cấu hình mặc định (giữ tên khóa YAML chuẩn để khớp với các file trong configs/*.yaml và best.pt)
CAU_HINH_MAC_DINH = {
    "name": "run",                 # Tên định danh lần chạy (dùng đặt tên thư mục trong runs/)
    "branch": "face",              # Nhánh mô hình: 'face' (khuôn mặt) | 'audio' (giọng nói)
    "data_root": ".",              # Thư mục gốc chứa dữ liệu sao cho <data_root>/data/splits tồn tại
    "splits_dir": None,            # Đường dẫn thư mục chia tập; None = tự tìm <data_root>/data/splits
    "cache_dir": ".cache",         # Thư mục lưu đệm (.npy) đã đọc để tăng tốc từ lần chạy thứ 2
    "num_classes": 7,              # Số lớp cảm xúc: 4 (DataViet), 7 (cơ bản), hoặc 10 (đầy đủ)
    "seed": 42,                    # Hạt giống ngẫu nhiên cố định để tái lập kết quả
    "device": "auto",              # Thiết bị tính toán: 'auto' | 'cpu' | 'cuda' | 'mps'
    "model": {
        "pretrained": True,        # Chỉ nhánh mặt: dùng trọng số ResNet-18 tiền huấn luyện trên ImageNet
        "remove_maxpool": False,   # Chỉ nhánh mặt: bỏ tầng MaxPool đầu tiên để giữ chi tiết ảnh nhỏ
        "input_size": 48,          # Chỉ nhánh mặt: kích thước cạnh ảnh đưa vào mạng (48 hoặc 96)
        "dropout": 0.3,            # Tỷ lệ tắt ngẫu nhiên nơ-ron (Dropout) để chống quá khớp (overfitting)
    },
    "train": {
        "epochs": 60,              # Tổng số vòng lặp huấn luyện tối đa
        "batch_size": 128,         # Số mẫu trong mỗi lô (batch)
        "optimizer": "adamw",      # Thuật toán tối ưu: 'adamw' | 'adam' | 'sgd'
        "lr": 1e-3,                # Tốc độ học khởi tạo (Learning Rate)
        "weight_decay": 1e-4,      # Hệ số phạt chuẩn L2 trên trọng số (Weight Decay)
        "warmup_epochs": 3,        # Số epoch khởi động tăng dần tuyến tính tốc độ học
        "min_lr_ratio": 0.01,      # Tỷ lệ tốc độ học tối thiểu ở cuối lịch Cosine Annealing
        "label_smoothing": 0.1,    # Hệ số làm mượt nhãn trong hàm mất mát Cross-Entropy
        "class_weight": "inv_sqrt",  # Cách tính trọng số bù lệch lớp: 'none' | 'inv' | 'inv_sqrt'
        "grad_clip": 1.0,          # Ngưỡng cắt chuẩn L2 của gradient (<= 0 là tắt)
        "amp": True,               # Bật tính toán độ chính xác hỗn hợp (Automatic Mixed Precision float16)
        "num_workers": 2,          # Số tiến trình con đọc dữ liệu song song (Windows nên đặt 0)
        "early_stop_patience": 12, # Số epoch liên tiếp không cải thiện trước khi dừng sớm (Early Stopping)
        "early_stop_metric": "val_macro_f1",  # Thước đo theo dõi dừng sớm: val_macro_f1 | val_acc | val_loss
    },
    "augment": {
        # Tham số tăng cường dữ liệu cho nhánh khuôn mặt
        "hflip": True, "rotation": 10, "translate": 0.05, "erasing": 0.25,
        # Tham số tăng cường phổ SpecAugment cho nhánh giọng nói
        "freq_mask": 16, "time_mask": 24, "n_masks": 2,
    },
    "logging": {
        "out_dir": "runs",         # Thư mục gốc lưu kết quả các lần huấn luyện
        "log_every_steps": 50,     # Ghi chỉ số loss/lr/grad vào steps.csv sau mỗi N bước
        "param_every_steps": 10,   # Lấy mẫu chuẩn gradient từng tham số sau mỗi N bước
        "hist_every_epochs": 1,    # Ghi biểu đồ tần suất (histogram) vào TensorBoard mỗi N epoch
        "tensorboard": True,       # Bật/tắt ghi log TensorBoard
    },
}
DEFAULTS = CAU_HINH_MAC_DINH  # Bí danh giữ tương thích ngược


def gop_sau(goc: dict, ghi_de: dict) -> dict:
    """Gộp đệ quy từ điển cấu hình `ghi_de` đè lên từ điển `goc`."""
    ket_qua = copy.deepcopy(goc)
    for khoa, gia_tri in (ghi_de or {}).items():
        if isinstance(gia_tri, dict) and isinstance(ket_qua.get(khoa), dict):
            ket_qua[khoa] = gop_sau(ket_qua[khoa], gia_tri)
        else:
            ket_qua[khoa] = gia_tri
    return ket_qua


def ap_dung_ghi_de(cau_hinh: dict, danh_sach_ghi_de) -> dict:
    """Áp dụng danh sách chuỗi ghi đè dạng ['train.epochs=5', 'model.pretrained=false', ...]."""
    cau_hinh = copy.deepcopy(cau_hinh)
    for muc in danh_sach_ghi_de or []:
        if "=" not in muc:
            raise ValueError(f"--set cần dạng khóa=giá_trị, nhận: {muc!r}")
        khoa, chuoi_gia_tri = muc.split("=", 1)
        gia_tri = yaml.safe_load(chuoi_gia_tri)  # Tự động ép kiểu số, bool, chuỗi theo chuẩn YAML
        nut_hien_tai = cau_hinh
        cac_phan = khoa.strip().split(".")
        for phan in cac_phan[:-1]:
            nut_hien_tai = nut_hien_tai.setdefault(phan, {})
        nut_hien_tai[cac_phan[-1]] = gia_tri
    return cau_hinh


def kiem_tra_hop_le(cau_hinh: dict) -> dict:
    """Kiểm tra tính hợp lệ của các trường cấu hình quan trọng."""
    if cau_hinh["branch"] not in ("face", "audio"):
        raise ValueError("branch phải là 'face' hoặc 'audio'")
    if not 2 <= int(cau_hinh["num_classes"]) <= 10:
        raise ValueError("num_classes phải trong khoảng 2..10")
    if cau_hinh["train"]["class_weight"] not in ("none", "inv", "inv_sqrt"):
        raise ValueError("train.class_weight phải là none | inv | inv_sqrt")
    if cau_hinh["train"]["optimizer"] not in ("adamw", "adam", "sgd"):
        raise ValueError("train.optimizer phải là adamw | adam | sgd")
    return cau_hinh


def doc_cau_hinh(duong_dan, danh_sach_ghi_de=None) -> dict:
    """Đọc file YAML tại `duong_dan`, gộp vào mặc định, áp dụng `--set` và kiểm tra hợp lệ."""
    with open(duong_dan, "r", encoding="utf-8") as tep:
        cau_hinh_nguoi_dung = yaml.safe_load(tep) or {}
    cau_hinh = gop_sau(CAU_HINH_MAC_DINH, cau_hinh_nguoi_dung)
    cau_hinh = ap_dung_ghi_de(cau_hinh, danh_sach_ghi_de)
    return kiem_tra_hop_le(cau_hinh)


def luu_cau_hinh(cau_hinh: dict, duong_dan) -> None:
    """Ghi từ điển cấu hình ra file YAML UTF-8."""
    with open(Path(duong_dan), "w", encoding="utf-8") as tep:
        yaml.safe_dump(cau_hinh, tep, sort_keys=False, allow_unicode=True)


# Bí danh tiếng Anh giữ tương thích ngược
deep_merge = gop_sau
apply_overrides = ap_dung_ghi_de
validate = kiem_tra_hop_le
load_config = doc_cau_hinh
save_config = luu_cau_hinh
