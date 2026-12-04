"""Nhánh tiếng: BiLSTM trên Mel-spectrogram cho 10 cảm xúc.

Kiến trúc: Conv stem -> flatten theo tần số -> BiLSTM 2 tầng -> head.

Input  : [B,1,128,128] log-mel (128 mel x 128 khung)
Output : logits [B,num_classes]
"""
import torch
import torch.nn as nn


class AudioBiLSTM(nn.Module):
    """Conv stem (2 tầng) -> BiLSTM 2 tầng bidirectional -> head hidden cuối."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 hidden_size: int = 128, num_layers: int = 2,
                 n_mels: int = 128, n_frames: int = 128):
        super().__init__()
        self.n_mels = n_mels

        # Conv stem: giam tan so khung, tang so kenh
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # [B,64,64,64]
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),          # [B,64,32,32]
        )
        # Sau conv: [B,64,32,32] -> de tensor lai thanh [B, T=32, F=64*32]
        self.time_steps = n_frames // 4

        self.lstm = nn.LSTM(
            input_size=64 * 32,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, num_classes),
        )

    def forward(self, x):
        x = self.conv(x)                       # [B,64,32,32]
        b, c, h, w = x.shape
        # ghep chieu tan so vao feature, giu truc thoi gian
        x = x.permute(0, 3, 1, 2).contiguous()  # [B,W=32,C=64,H=32]
        x = x.reshape(b, w, c * h)              # [B,32,64*32]
        out, _ = self.lstm(x)                  # [B,32,256]
        last = out[:, -1, :]                    # hidden state cuoi
        return self.head(last)


def build_audio_model(num_classes: int = 10, dropout: float = 0.3,
                      **kwargs) -> AudioBiLSTM:
    return AudioBiLSTM(num_classes=num_classes, dropout=dropout, **kwargs)
