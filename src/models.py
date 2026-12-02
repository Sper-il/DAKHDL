"""Hai mô hình mạng nơ-ron: FaceCNN (ResNet-18 ảnh xám) và AudioCNN (CNN 4 khối trên phổ Mel)."""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm


class FaceCNN(nn.Module):
    """Mô hình nhánh khuôn mặt: nhận ảnh xám [B, 1, 48, 48] -> xuất điểm phân lớp logits [B, so_lop].
    LƯU Ý: Giữ tên thuộc tính `self.backbone` và các tầng con `conv1, fc...` để khớp khóa trong file best.pt đã train.
    """

    def __init__(self, num_classes=7, pretrained=True, remove_maxpool=False, input_size=48, dropout=0.0):
        super().__init__()
        mang_nen, da_tai_pretrained = None, False
        if pretrained:
            try:
                # Tải mạng ResNet-18 với trọng số tiền huấn luyện trên ImageNet
                mang_nen = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
                da_tai_pretrained = True
            except Exception as loi:  # Không có kết nối mạng hoặc không tải được trọng số
                warnings.warn(f"Không tải được trọng số ImageNet ({type(loi).__name__}); dùng khởi tạo ngẫu nhiên.")
        if mang_nen is None:
            mang_nen = tvm.resnet18(weights=None)
        self.pretrained_loaded = da_tai_pretrained  # Cờ báo đã nạp thành công trọng số ImageNet hay chưa

        # Thay tầng tích chập đầu tiên từ 3 kênh màu (RGB) sang 1 kênh ảnh xám
        conv1_cu = mang_nen.conv1
        mang_nen.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():  # Khởi tạo trọng số kênh xám bằng trung bình cộng 3 kênh màu RGB
            mang_nen.conv1.weight.copy_(conv1_cu.weight.mean(dim=1, keepdim=True))

        if remove_maxpool:
            # Tùy chọn bỏ tầng MaxPool đầu tiên để giữ độ phân giải không gian cho ảnh nhỏ
            mang_nen.maxpool = nn.Identity()

        so_chieu_dac_trung = mang_nen.fc.in_features  # Số chiều đầu vào tầng phân loại cuối (512 với ResNet-18)
        # Thay tầng phân loại cuối (fc) kèm Dropout để xuất ra đúng `num_classes` lớp cảm xúc
        mang_nen.fc = (nn.Sequential(nn.Dropout(dropout), nn.Linear(so_chieu_dac_trung, num_classes))
                       if dropout > 0 else nn.Linear(so_chieu_dac_trung, num_classes))
        self.backbone = mang_nen             # Giữ tên `backbone` để khớp khóa state_dict trong best.pt
        self.input_size = int(input_size)    # Kích thước cạnh ảnh mục tiêu trước khi đưa qua ResNet (48 hoặc 96)

    def forward(self, anh_dau_vao):
        # Hàm truyền tiến chuẩn của PyTorch (bắt buộc tên là `forward`)
        if anh_dau_vao.shape[-1] != self.input_size:
            # Nội suy song tuyến (bilinear) lên kích thước `input_size x input_size` (ví dụ 48x48 -> 96x96)
            anh_dau_vao = F.interpolate(
                anh_dau_vao, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
            )
        return self.backbone(anh_dau_vao)


class AudioCNN(nn.Module):
    """Mô hình nhánh giọng nói: nhận phổ Mel [B, 1, 128, 128] -> xuất logits [B, so_lop];
    Gồm 4 khối (Conv2d-BatchNorm2d-ReLU)x2 + MaxPool2d.
    LƯU Ý: Giữ tên thuộc tính `self.features` và `self.head` để khớp khóa trong file best.pt đã train.
    """

    def __init__(self, num_classes=7, dropout=0.3):
        super().__init__()

        def tao_khoi_conv(so_kenh_vao, so_kenh_ra):
            """Tạo 1 khối gồm 2 lớp tích chập 3x3 kèm chuẩn hóa lô (BatchNorm), kích hoạt ReLU và gộp cực đại 2x2."""
            return nn.Sequential(
                nn.Conv2d(so_kenh_vao, so_kenh_ra, 3, padding=1, bias=False),
                nn.BatchNorm2d(so_kenh_ra),
                nn.ReLU(inplace=True),
                nn.Conv2d(so_kenh_ra, so_kenh_ra, 3, padding=1, bias=False),
                nn.BatchNorm2d(so_kenh_ra),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        # Nhánh trích xuất đặc trưng phổ âm thanh (giữ tên `features` để khớp state_dict trong best.pt)
        self.features = nn.Sequential(
            tao_khoi_conv(1, 32),      # Khối 0: [B, 1, 128, 128]  -> [B, 32, 64, 64]
            tao_khoi_conv(32, 64),     # Khối 1: [B, 32, 64, 64]   -> [B, 64, 32, 32]
            tao_khoi_conv(64, 128),    # Khối 2: [B, 64, 32, 32]   -> [B, 128, 16, 16]
            tao_khoi_conv(128, 256),   # Khối 3: [B, 128, 16, 16]  -> [B, 256, 8, 8]
            nn.AdaptiveAvgPool2d(1),   # Gộp trung bình toàn cục:  -> [B, 256, 1, 1]
        )
        # Nhánh phân loại cuối (giữ tên `head` để khớp state_dict trong best.pt)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, pho_mel_dau_vao):
        # Hàm truyền tiến chuẩn của PyTorch (bắt buộc tên là `forward`)
        dac_trung = self.features(pho_mel_dau_vao)
        return self.head(dac_trung)


def dung_mo_hinh(cau_hinh: dict) -> nn.Module:
    """Khởi tạo mô hình FaceCNN hoặc AudioCNN dựa trên từ điển cấu hình `cau_hinh`."""
    so_lop = int(cau_hinh["num_classes"])
    cfg_mo_hinh = cau_hinh["model"]
    if cau_hinh["branch"] == "face":
        return FaceCNN(
            num_classes=so_lop,
            pretrained=bool(cfg_mo_hinh["pretrained"]),
            remove_maxpool=bool(cfg_mo_hinh["remove_maxpool"]),
            input_size=int(cfg_mo_hinh["input_size"]),
            dropout=float(cfg_mo_hinh["dropout"]),
        )
    return AudioCNN(num_classes=so_lop, dropout=float(cfg_mo_hinh["dropout"]))


# Bí danh tiếng Anh giữ tương thích ngược
MoHinhKhuonMat = FaceCNN
MoHinhGiongNoi = AudioCNN
build_model = dung_mo_hinh
