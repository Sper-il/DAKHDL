"""Loss và builder chung cho 2 nhánh.

Lưu ý kiến trúc thực tế đã train nằm ở `architectures.py` (`FaceCNN`, `AudioCNN`),
giữ nguyên tên thuộc tính (`backbone`, `features`, `head`) để khớp `state_dict` trong
`best.pt`. Module này là **facade** chuẩn theo skill: gọi từ `src.models` hoặc
`src.training` mà không cần biết chi tiết bên trong.
"""
from __future__ import annotations

import torch.nn as nn

__all__ = ["build_loss", "build_model"]


def build_loss(class_weights=None) -> nn.Module:
    """Cross-entropy có trọng số để xử lý mất cân bằng FER2013 (disgust rất ít)."""
    weight = None
    if class_weights is not None:
        import torch
        weight = torch.as_tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight)


def build_model(kind: str = "face", num_classes: int = 10, pretrained: bool = True,
                dropout: float = 0.3, input_size: int = 48,
                remove_maxpool: bool = False) -> nn.Module:
    """Dựng model theo nhánh.

    Args:
        kind: ``"face"`` (ResNet-18 ảnh xám) hoặc ``"audio"`` (CNN 4 khối trên phổ Mel).
        num_classes: số lớp đầu ra (7 cho checkpoint hiện có, 10 cho thang đầy đủ).
        pretrained: nạp trọng số ImageNet cho backbone mặt.
        dropout: xác suất dropout (chỉ dùng cho nhánh tiếng).
        input_size: cạnh ảnh đầu vào cho nhánh mặt (48 hoặc 96).
        remove_maxpool: bỏ tầng MaxPool đầu của ResNet (giữ độ phân giải cho ảnh nhỏ).

    Returns:
        ``nn.Module`` với input/output shape:
        - face:  ``[B, 1, input_size, input_size]`` -> ``[B, num_classes]``
        - audio: ``[B, 1, 128, 128]`` -> ``[B, num_classes]``
    """
    if kind == "face":
        from .architectures import FaceCNN
        return FaceCNN(
            num_classes=num_classes,
            pretrained=pretrained,
            remove_maxpool=remove_maxpool,
            input_size=input_size,
            dropout=dropout,
        )
    if kind == "audio":
        from .architectures import AudioCNN
        return AudioCNN(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"kind phải là face hoặc audio, nhận được: {kind}")
