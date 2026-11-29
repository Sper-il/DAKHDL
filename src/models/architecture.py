"""Loss và builder chung cho 2 nhánh (face + audio).

Registry variant:
  face : resnet50_gray | resnet50_gray_nopretrain
         | efficientnet_b0_gray | efficientnet_b2_gray
         | vit_small_gray
  audio: cnn_mel_4blocks | bilstm_mel
         | wav2vec2_base | wav2vec2_base_finetune
"""
from __future__ import annotations

import torch.nn as nn

# Variant nao doc waveform thay vi mel-spectrogram
RAW_WAVEFORM_VARIANTS = {"wav2vec2_base", "wav2vec2_base_finetune"}

FACE_VARIANTS = [
    "resnet50_gray",
    "resnet50_gray_nopretrain",
    "efficientnet_b0_gray",
    "efficientnet_b2_gray",
    "vit_small_gray",
]

AUDIO_VARIANTS = [
    "cnn_mel_4blocks",
    "bilstm_mel",
    "wav2vec2_base",
    "wav2vec2_base_finetune",
]


def build_loss(class_weights=None) -> nn.Module:
    """Cross-entropy có trọng số để xử lý mất cân bằng FER2013 (disgust rất ít)."""
    weight = None
    if class_weights is not None:
        import torch
        weight = torch.as_tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight)


def build_face_model(variant: str = "resnet50_gray", num_classes: int = 10,
                     pretrained: bool = True, dropout: float = 0.3):
    """Dung model nhanh mat theo variant."""
    if variant in ("resnet50_gray", "resnet50_gray_nopretrain"):
        from .face_cnn import build_face_model as _b
        return _b(num_classes=num_classes,
                  pretrained=pretrained and variant == "resnet50_gray",
                  dropout=dropout)
    if variant == "efficientnet_b0_gray":
        from .face_efficientnet import build_face_model as _b
        return _b(num_classes=num_classes, pretrained=pretrained,
                  dropout=dropout, arch="b0")
    if variant == "efficientnet_b2_gray":
        from .face_efficientnet import build_face_model as _b
        return _b(num_classes=num_classes, pretrained=pretrained,
                  dropout=dropout, arch="b2")
    if variant == "vit_small_gray":
        from .face_vit import build_face_model as _b
        return _b(num_classes=num_classes, pretrained=pretrained,
                  dropout=dropout)
    raise ValueError(f"face variant khong hop le: {variant}. "
                     f"Chon trong: {FACE_VARIANTS}")


def build_audio_model(variant: str = "cnn_mel_4blocks", num_classes: int = 10,
                      pretrained: bool = True, dropout: float = 0.3,
                      wav2vec2_cfg: dict | None = None):
    """Dung model nhanh tieng theo variant."""
    if variant == "cnn_mel_4blocks":
        from .audio_cnn import build_audio_model as _b
        return _b(num_classes=num_classes, dropout=dropout)
    if variant == "bilstm_mel":
        from .audio_lstm import build_audio_model as _b
        return _b(num_classes=num_classes, dropout=dropout)
    if variant in ("wav2vec2_base", "wav2vec2_base_finetune"):
        from .audio_wav2vec import build_audio_model as _b
        cfg = wav2vec2_cfg or {}
        return _b(
            num_classes=num_classes,
            dropout=dropout,
            model_name=cfg.get("model_name", "facebook/wav2vec2-base"),
            freeze_feature_encoder=(
                variant == "wav2vec2_base_finetune"
                if "freeze_feature_encoder" not in cfg
                else cfg["freeze_feature_encoder"]
            ),
            sample_rate=cfg.get("sample_rate", 16000),
        )
    raise ValueError(f"audio variant khong hop le: {variant}. "
                     f"Chon trong: {AUDIO_VARIANTS}")


def build_model(kind: str = "face", variant: str | None = None,
                num_classes: int = 10, pretrained: bool = True,
                dropout: float = 0.3, wav2vec2_cfg: dict | None = None):
    """Builder chung: kind = face | audio.

    `variant=None` -> dung default cho kind (xem module docstring).
    """
    if kind == "face":
        return build_face_model(variant or "resnet50_gray",
                                num_classes=num_classes,
                                pretrained=pretrained, dropout=dropout)
    if kind == "audio":
        return build_audio_model(variant or "cnn_mel_4blocks",
                                 num_classes=num_classes,
                                 pretrained=pretrained, dropout=dropout,
                                 wav2vec2_cfg=wav2vec2_cfg)
    raise ValueError(f"kind phai la face hoac audio, nhan duoc: {kind}")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Dem so tham so cua model."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
