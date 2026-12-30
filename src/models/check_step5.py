"""Kiểm tra Bước 5: shape đầu ra của ResNet18 mặt, VGG4 tiếng và late fusion.

Chạy: python -m src.models.check_step5 [--pretrained] [--batch-size 2]
Mặc định không tải pretrained để kiểm tra nhanh; thêm --pretrained để tải trọng số ImageNet.
"""

from __future__ import annotations

import argparse

import torch

from ..data.datasets.dataloaders import audio_loader, face_loader
from .audio_vgg import build_audio_model
from .face_resnet import build_face_model
from .fusion import build_fusion_model


def count_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra model Bước 5.")
    parser.add_argument("--pretrained", action="store_true", help="Tải trọng số ImageNet cho ResNet18")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--face-weight", type=float, default=0.5)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cpu")

    face_model = build_face_model(pretrained=args.pretrained).to(device).eval()
    audio_model = build_audio_model().to(device).eval()
    fusion = build_fusion_model(face_model, audio_model, face_weight=args.face_weight).to(device).eval()

    print(f"FaceResNet18 (pretrained={args.pretrained}): trainable/total = {count_params(face_model)}")
    print(f"AudioVGG4: trainable/total = {count_params(audio_model)}")
    print(f"Late fusion: face_weight = {float(fusion.face_weight):.4f}")

    # Tensor giả lập đúng shape đầu ra của Bước 4
    x_face = torch.randn(args.batch_size, 3, 224, 224)
    x_audio = torch.randn(args.batch_size, 1, 64, 188)
    with torch.no_grad():
        logits_face = face_model(x_face)
        logits_audio = audio_model(x_audio)
        parts = fusion.forward_parts(x_face, x_audio)
    print(f"face logits:  {tuple(logits_face.shape)} (kỳ vọng ({args.batch_size}, 7))")
    print(f"audio logits: {tuple(logits_audio.shape)} (kỳ vọng ({args.batch_size}, 7))")
    print(f"fusion probs: {tuple(parts['probs_fused'].shape)}, row sums = {parts['probs_fused'].sum(1).tolist()}")
    assert logits_face.shape == (args.batch_size, 7)
    assert logits_audio.shape == (args.batch_size, 7)
    assert parts["probs_fused"].shape == (args.batch_size, 7)
    assert torch.allclose(parts["probs_fused"].sum(1), torch.ones(args.batch_size), atol=1e-5)

    # Batch thật từ DataLoader Bước 4
    normalization = "imagenet" if args.pretrained else "dataset"
    face_batch, face_y = next(iter(face_loader("face_train", "train", args.batch_size, normalization=normalization)))
    audio_batch, audio_y = next(iter(audio_loader("audio_train", "train", args.batch_size)))
    print(f"batch thật mặt: X{tuple(face_batch.shape)} y={face_y.tolist()} normalization={normalization}")
    print(f"batch thật tiếng: X{tuple(audio_batch.shape)} y={audio_y.tolist()}")
    with torch.no_grad():
        real_parts = fusion.forward_parts(face_batch.to(device), audio_batch.to(device))
    print(f"fusion trên batch thật: probs{tuple(real_parts['probs_fused'].shape)}")
    assert real_parts["probs_fused"].shape == (args.batch_size, 7)
    print("Bước 5 đạt: ResNet18 mặt, VGG4 tiếng và late fusion đều cho logits/probs (B, 7) hợp lệ.")


if __name__ == "__main__":
    main()
