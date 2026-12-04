"""Nhánh tiếng: Wav2Vec 2.0 trên waveform thô cho 10 cảm xúc.

Input  : [B,16000] waveform 16 kHz mono (1 giay), zero-mean unit-variance
Output : logits [B,num_classes]

Yêu cầu: pip install transformers
Trọng số pretrained tải tự động (~360 MB) cần mạng ở lần chạy đầu.
"""
import torch
import torch.nn as nn


class AudioWav2Vec2(nn.Module):
    """Wav2Vec2 pretrained + head phân loại.

    `freeze_feature_encoder=True` (mặc định) đóng băng CNN feature extractor,
    chỉ train transformer + head -> nhẹ hơn nhiều, hợp khi chỉ có CPU.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3,
                 model_name: str = "facebook/wav2vec2-base",
                 freeze_feature_encoder: bool = True,
                 sample_rate: int = 16000):
        super().__init__()
        from transformers import Wav2Vec2Model

        self.sample_rate = sample_rate
        self.wav2vec = Wav2Vec2Model.from_pretrained(
            model_name,
            do_stable_layer_norm=False,
        )
        if freeze_feature_encoder:
            self.wav2vec.feature_extractor._freeze_parameters()

        hidden = self.wav2vec.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        # x: [B, T] hoặc [B, 1, T] -> [B, T]
        if x.dim() == 3:
            x = x.squeeze(1)
        out = self.wav2vec(x).last_hidden_state   # [B, T', hidden]
        cls = out[:, 0, :]                        # token dau
        return self.head(cls)


def build_audio_model(num_classes: int = 10, dropout: float = 0.3,
                      model_name: str = "facebook/wav2vec2-base",
                      freeze_feature_encoder: bool = True,
                      sample_rate: int = 16000) -> AudioWav2Vec2:
    return AudioWav2Vec2(num_classes=num_classes, dropout=dropout,
                         model_name=model_name,
                         freeze_feature_encoder=freeze_feature_encoder,
                         sample_rate=sample_rate)
