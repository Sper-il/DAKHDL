"""Nhánh mặt (Bước 5): ResNet18 pretrained cho phân loại cảm xúc khuôn mặt.

Đầu vào: tensor ảnh (B, 3, 224, 224) từ FaceDataset.
Đầu ra: logits (B, 7) theo đúng thứ tự nhãn trong ``src.data.common.EMOTIONS``.

Lưu ý chuẩn hóa: ResNet18 pretrained được train với thống kê ImageNet, nên khi
``pretrained=True`` cần nạp FaceDataset bằng ``normalization="imagenet"``.
Khi ``pretrained=False`` (train từ đầu) dùng mặc định "dataset" (fit từ face_train train).
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ..data.common import EMOTIONS

NUM_CLASSES = len(EMOTIONS)


class FaceResNet18(nn.Module):
    """ResNet18 (torchvision), thay lớp fc cuối bằng đầu phân loại NUM_CLASSES lớp."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features  # 512
        if dropout and dropout > 0:
            backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            backbone.fc = nn.Linear(in_features, num_classes)
        self.model = backbone
        self.num_classes = num_classes
        self.feature_dim = in_features
        self.pretrained = pretrained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)


def build_face_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> FaceResNet18:
    return FaceResNet18(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
