"""Nhánh mặt: EfficientNet-B0 / B2 grayscale cho 10 cảm xúc.

Input  : [B,1,48,48]
Output : logits [B,num_classes]
"""
import torch
import torch.nn as nn
from torchvision import models


def _gray_stem(stem: nn.Sequential) -> nn.Sequential:
    """Thay Conv2d đầu (3 kênh) bằng bản 1 kênh, khởi tạo bằng trung bình RGB."""
    layers = list(stem.children())
    old = layers[0]
    assert isinstance(old, nn.Conv2d), f"Stem khong bat dau bang Conv2d: {type(old)}"
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                    stride=old.stride, padding=old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():
        new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    layers[0] = new
    return nn.Sequential(*layers)


class FaceEfficientNet(nn.Module):
    """EfficientNet (B0 hoặc B2) 1 kênh, pretrained ImageNet."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True,
                 dropout: float = 0.3, arch: str = "b0"):
        super().__init__()
        if arch == "b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
        elif arch == "b2":
            weights = models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b2(weights=weights)
        else:
            raise ValueError(f"arch phai la b0 hoac b2, nhan duoc: {arch}")

        net.features[0][0] = _gray_stem(net.features[0])
        # classifier = [Dropout, Linear]; thay Linear bằng head mới có dropout
        in_features = net.classifier[1].in_features
        net.classifier = nn.Sequential(nn.Dropout(dropout),
                                      nn.Linear(in_features, num_classes))
        self.net = net
        self.arch = arch

    def forward(self, x):
        return self.net(x)


def build_face_model(num_classes: int = 10, pretrained: bool = True,
                     dropout: float = 0.3, arch: str = "b0") -> FaceEfficientNet:
    return FaceEfficientNet(num_classes=num_classes, pretrained=pretrained,
                             dropout=dropout, arch=arch)
