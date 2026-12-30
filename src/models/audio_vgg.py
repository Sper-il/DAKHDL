"""Nhánh tiếng (Bước 5): VGG 4 khối cho log-mel spectrogram.

Kiến trúc kiểu VGG: 4 khối liên tiếp, mỗi khối gồm các lớp Conv2d 3x3 + BatchNorm
+ ReLU, kết thúc bằng MaxPool2d(2). Số kênh tăng dần 32 -> 64 -> 128 -> 256.
Cuối mạng dùng AdaptiveAvgPool2d((4, 4)) để cố định kích thước đặc trưng bất kể
độ dài thời gian đầu vào, rồi MLP phân loại 7 lớp.

Đầu vào: tensor log-mel (B, 1, 64, 188) từ AudioDataset.
Đầu ra: logits (B, 7) theo đúng thứ tự nhãn trong ``src.data.common.EMOTIONS``.
"""

from __future__ import annotations

import torch
from torch import nn

from ..data.common import EMOTIONS

NUM_CLASSES = len(EMOTIONS)
DEFAULT_CHANNELS = (32, 64, 128, 256)


def _vgg_block(in_channels: int, out_channels: int, num_convs: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    channels = in_channels
    for _ in range(num_convs):
        layers += [
            nn.Conv2d(channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        channels = out_channels
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class AudioVGG4(nn.Module):
    """VGG 4 khối tự xây cho đầu vào log-mel 1 kênh."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        channels: tuple[int, ...] = DEFAULT_CHANNELS,
        dropout: float = 0.3,
        pooled_size: tuple[int, int] = (4, 4),
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("VGG nhánh tiếng phải có đúng 4 khối (channels dài 4).")

        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            blocks.append(_vgg_block(in_channels, out_channels))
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
    dropout: float = 0.3,
) -> AudioVGG4:
    return AudioVGG4(num_classes=num_classes, channels=channels, dropout=dropout)
