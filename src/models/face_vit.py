"""Nhánh mặt: Vision Transformer (ViT-S/16, patch 4) grayscale cho 10 cảm xúc.

Dung `transformers.ViTModel` (google/vit-small-patch16-224) vi torchvision
chi co ViT-B/16 (86M tham so - qua nang cho anh 48x48).

Input  : [B,1,48,48] -> patch 4x4 -> luoi 12x12 = 144 token
Output : logits [B,num_classes]
"""
import torch
import torch.nn as nn


class FaceViT(nn.Module):
    """ViT-S/16 1 kenh, patch 4, image 48 -> 144 token."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True,
                 dropout: float = 0.3, image_size: int = 48, patch_size: int = 4,
                 model_name: str = "google/vit-small-patch16-224"):
        super().__init__()
        from transformers import ViTModel

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        if pretrained:
            self.vit = ViTModel.from_pretrained(
                model_name,
                image_size=image_size,
                patch_size=patch_size,
                num_channels=1,
                ignore_mismatched_sizes=True,
            )
        else:
            from transformers import ViTConfig
            cfg = ViTConfig(
                image_size=image_size,
                patch_size=patch_size,
                num_channels=1,
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                intermediate_size=1536,
            )
            self.vit = ViTModel(cfg)

        hidden = self.vit.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        out = self.vit(pixel_values=x).last_hidden_state   # [B, 1+144, hidden]
        cls = out[:, 0, :]                                 # token CLS
        return self.head(cls)


def build_face_model(num_classes: int = 10, pretrained: bool = True,
                     dropout: float = 0.3, image_size: int = 48,
                     patch_size: int = 4,
                     model_name: str = "google/vit-small-patch16-224") -> FaceViT:
    return FaceViT(num_classes=num_classes, pretrained=pretrained,
                   dropout=dropout, image_size=image_size,
                   patch_size=patch_size, model_name=model_name)
