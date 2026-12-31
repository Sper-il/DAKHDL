"""Nhánh tiếng (Bước 5): VGG 4 khối cho log-mel spectrogram.

Kiến trúc kiểu VGG: 4 khối liên tiếp, mỗi khối gồm các lớp Conv2d 3x3 + BatchNorm
+ ReLU (+ Dropout nhẹ tuỳ chọn), kết thúc bằng MaxPool2d(2). Số kênh tăng dần
32 -> 64 -> 128 -> 256.

Điểm khác quan trọng so với bản cũ: đầu phân loại dùng global average pooling
``(1, 1)`` thay vì ``(4, 4)`` và hidden_dim 128 thay vì 256 kèm dropout 0,5.
Bản cũ có lớp Linear đầu tiên khoảng 1,05 triệu tham số (4096x256) cho chỉ
khoảng 1.000 mẫu train; bản mới giảm lớp đó xuống khoảng 33 nghìn tham số,
đúng tỷ lệ hơn với quy mô dữ liệu RAVDESS và giảm overfitting. Hệ quả:
checkpoint ``best.pt`` của lần train cũ **không** nạp trực tiếp vào kiến trúc
mới (khác hình dạng classifier) — phải train lại bằng code mới này.
"""

from __future__ import annotations

import torch
from torch import nn

from ..data.common import EMOTIONS

NUM_CLASSES = len(EMOTIONS)
DEFAULT_CHANNELS = (32, 64, 128, 256)


def _vgg_block(in_channels: int, out_channels: int, num_convs: int = 2, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = in_channels
    for _ in range(num_convs):
        layers += [
            nn.Conv2d(channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        channels = out_channels
    if dropout and dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class AudioVGG4(nn.Module):
    """VGG 4 khối tự xây cho đầu vào log-mel 1 kênh, đầu phân loại nhỏ gọn."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels: tuple[int, ...] = DEFAULT_CHANNELS,
        dropout: float = 0.5,
        pooled_size: tuple[int, int] = (1, 1),
        hidden_dim: int = 128,
        block_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("VGG nhánh tiếng phải có đúng 4 khối (channels dài 4).")

        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            blocks.append(_vgg_block(in_channels, out_channels, dropout=block_dropout))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(pooled_size)
        flat_dim = channels[-1] * pooled_size[0] * pooled_size[1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.num_classes = num_classes
        self.channels = channels
        self.pooled_size = pooled_size
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)


def build_audio_model(
    num_classes: int = NUM_CLASSES,
    channels: tuple[int, ...] = DEFAULT_CHANNELS,
    dropout: float = 0.5,
    pooled_size: tuple[int, int] = (1, 1),
    hidden_dim: int = 128,
    block_dropout: float = 0.1,
) -> AudioVGG4:
    return AudioVGG4(
        num_classes=num_classes,
        channels=channels,
        dropout=dropout,
        pooled_size=pooled_size,
        hidden_dim=hidden_dim,
        block_dropout=block_dropout,
    )
