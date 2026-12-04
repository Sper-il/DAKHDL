"""Loss và builder chung cho 2 nhánh.

Lưu ý kiến trúc thực tế đã train nằm ở `architectures.py` (`FaceCNN`, `AudioCNN`),
giữ nguyên tên thuộc tính (`backbone`, `features`, `head`) để khớp `state_dict` trong
`best.pt`. Module này là **facade** chuẩn theo skill: gọi từ `src.models` hoặc
`src.training` mà không cần biết chi tiết bên trong.

Hỗ trợ **variant** (dùng cho khối T — tuning/hyperparameter search):
  - Mặt:  `resnet18_gray` (mặc định — kiến trúc đã train), `resnet50_gray`,
          `resnet50_gray_nopretrain`, `efficientnet_b0_gray`,
          `efficientnet_b2_gray`, `vit_small_gray`
  - Tiếng: `cnn_mel_4blocks` (mặc định — kiến trúc đã train), `bilstm_mel`,
          `wav2vec2_base`, `wav2vec2_base_finetune`
"""
from __future__ import annotations

import torch.nn as nn

__all__ = [
    "build_loss", "build_model", "count_parameters",
    "FACE_VARIANTS", "AUDIO_VARIANTS", "RAW_WAVEFORM_VARIANTS",
]

# Variant nào đọc waveform thô thay vì mel-spectrogram
RAW_WAVEFORM_VARIANTS = {"wav2vec2_base", "wav2vec2_base_finetune"}

FACE_VARIANTS = [
    "resnet18_gray",              # mặc định — khớp checkpoint đã train
    "resnet50_gray",
    "resnet50_gray_nopretrain",
    "efficientnet_b0_gray",
    "efficientnet_b2_gray",
    "vit_small_gray",
]

AUDIO_VARIANTS = [
    "cnn_mel_4blocks",            # mặc định — khớp checkpoint đã train
    "bilstm_mel",
    "wav2vec2_base",
    "wav2vec2_base_finetune",
]

# Variant tương ứng kiến trúc đã train (dùng khi không chỉ định variant)
VARIANT_MAC_DINH = {"face": "resnet18_gray", "audio": "cnn_mel_4blocks"}


def build_loss(class_weights=None) -> nn.Module:
    """Cross-entropy có trọng số để xử lý mất cân bằng FER2013 (disgust rất ít)."""
    weight = None
    if class_weights is not None:
        import torch
        weight = torch.as_tensor(class_weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight)


def _build_face_variant(variant: str, num_classes: int, pretrained: bool,
                        dropout: float, input_size: int = 48,
                        remove_maxpool: bool = False) -> nn.Module:
    """Dựng model nhánh mặt theo variant."""
    if variant == "resnet18_gray":
        # Kiến trúc đã train — giữ nguyên để load được state_dict checkpoint.
        from .architectures import FaceCNN
        return FaceCNN(
            num_classes=num_classes,
            pretrained=pretrained,
            remove_maxpool=remove_maxpool,
            input_size=input_size,
            dropout=dropout,
        )
    if variant in ("resnet50_gray", "resnet50_gray_nopretrain"):
        from .face_cnn import build_face_model as _b
        return _b(num_classes=num_classes,
                  pretrained=pretrained and variant == "resnet50_gray",
                  dropout=dropout)
    if variant in ("efficientnet_b0_gray", "efficientnet_b2_gray"):
        from .face_efficientnet import build_face_model as _b
        return _b(num_classes=num_classes, pretrained=pretrained,
                  dropout=dropout, arch="b0" if "b0" in variant else "b2")
    if variant == "vit_small_gray":
        from .face_vit import build_face_model as _b
        return _b(num_classes=num_classes, pretrained=pretrained,
                  dropout=dropout, image_size=input_size)
    raise ValueError(f"face variant không hợp lệ: {variant}. "
                     f"Chọn trong: {FACE_VARIANTS}")


def _build_audio_variant(variant: str, num_classes: int, dropout: float,
                         wav2vec2_cfg: dict | None = None) -> nn.Module:
    """Dựng model nhánh tiếng theo variant."""
    if variant == "cnn_mel_4blocks":
        # Kiến trúc đã train — giữ nguyên để load được state_dict checkpoint.
        from .architectures import AudioCNN
        return AudioCNN(num_classes=num_classes, dropout=dropout)
    if variant == "bilstm_mel":
        from .audio_lstm import build_audio_model as _b
        return _b(num_classes=num_classes, dropout=dropout)
    if variant in RAW_WAVEFORM_VARIANTS:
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
    raise ValueError(f"audio variant không hợp lệ: {variant}. "
                     f"Chọn trong: {AUDIO_VARIANTS}")


def build_model(kind: str = "face", variant: str | None = None,
                num_classes: int = 7, pretrained: bool = True,
                dropout: float = 0.3, input_size: int = 48,
                remove_maxpool: bool = False,
                wav2vec2_cfg: dict | None = None) -> nn.Module:
    """Dựng model theo nhánh.

    Args:
        kind: ``"face"`` (ResNet-18 ảnh xám) hoặc ``"audio"`` (CNN 4 khối trên phổ Mel).
        variant: kiến trúc con (xem `FACE_VARIANTS` / `AUDIO_VARIANTS`). Mặc định
            ``None`` -> variant chuẩn đã train.
        num_classes: số lớp đầu ra (7 = thang chuẩn của project).
        pretrained: nạp trọng số ImageNet cho backbone mặt.
        dropout: xác suất dropout.
        input_size: cạnh ảnh đầu vào cho nhánh mặt (48 hoặc 96).
        remove_maxpool: bỏ tầng MaxPool đầu của ResNet (giữ độ phân giải cho ảnh nhỏ).

    Returns:
        ``nn.Module`` với input/output shape:
        - face:  ``[B, 1, input_size, input_size]`` -> ``[B, num_classes]``
        - audio: ``[B, 1, 128, 128]`` -> ``[B, num_classes]``
    """
    if kind == "face":
        variant = variant or VARIANT_MAC_DINH["face"]
        return _build_face_variant(variant, num_classes, pretrained, dropout,
                                   input_size=input_size,
                                   remove_maxpool=remove_maxpool)
    if kind == "audio":
        variant = variant or VARIANT_MAC_DINH["audio"]
        return _build_audio_variant(variant, num_classes, dropout,
                                    wav2vec2_cfg=wav2vec2_cfg)
    raise ValueError(f"kind phải là face hoặc audio, nhận được: {kind}")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Đếm số tham số của model."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
