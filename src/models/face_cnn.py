"""Nhánh mặt: ResNet-50 grayscale cho 10 cảm xúc.

Input  : [B,1,48,48] ảnh xám, normalize mean 0,5 std 0,5
Output : logits [B,num_classes]
"""
import torch
import torch.nn as nn
from torchvision import models


def _gray_conv1(conv: nn.Conv2d) -> nn.Conv2d:
    """Chuyển conv1 3 kênh -> 1 kênh, giữ trọng số bằng trung bình RGB."""
    old = conv
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                    stride=old.stride, padding=old.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    return new


class FaceResNet50(nn.Module):
    """ResNet-50 1 kênh, pretrained ImageNet."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        backbone.conv1 = _gray_conv1(backbone.conv1)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return b.fc(x)


def build_face_model(num_classes: int = 10, pretrained: bool = True,
                     dropout: float = 0.3) -> FaceResNet50:
    return FaceResNet50(num_classes=num_classes, pretrained=pretrained,
                        dropout=dropout)
