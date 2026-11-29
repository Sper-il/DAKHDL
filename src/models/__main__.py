"""Verify nhanh module models: forward 1 batch gia cho TAT CA variant."""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser(description="Forward 1 batch cho cac variant")
    ap.add_argument("--branch", choices=["face", "audio"], default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--pretrained", action="store_true",
                    help="Dung trong so pretrained (can mang tai trong so)")
    args = ap.parse_args()

    from .architecture import (build_model, build_loss, count_parameters,
                               FACE_VARIANTS, AUDIO_VARIANTS)
    from .fusion import fuse_probs

    face_variants = [args.variant] if (args.branch == "face" and args.variant) \
        else ([] if args.branch == "audio" else FACE_VARIANTS)
    audio_variants = [args.variant] if (args.branch == "audio" and args.variant) \
        else ([] if args.branch == "face" else AUDIO_VARIANTS)

    # 1) Face variants
    for v in face_variants:
        try:
            model = build_model("face", variant=v, num_classes=10,
                                pretrained=args.pretrained).eval()
            with torch.no_grad():
                out = model(torch.randn(2, 1, 48, 48))
            n = count_parameters(model) / 1e6
            nt = count_parameters(model, trainable_only=True) / 1e6
            print(f"[face] {v:<28} out={tuple(out.shape)} "
                  f"params={n:.2f}M (trainable {nt:.2f}M)")
        except Exception as e:
            print(f"[face] {v:<28} LOI: {type(e).__name__}: {e}")

    # 2) Audio variants
    for v in audio_variants:
        try:
            model = build_model("audio", variant=v, num_classes=10).eval()
            x = (torch.randn(2, 16000) if "wav2vec" in v
                 else torch.randn(2, 1, 128, 128))
            with torch.no_grad():
                out = model(x)
            n = count_parameters(model) / 1e6
            nt = count_parameters(model, trainable_only=True) / 1e6
            print(f"[audio] {v:<28} out={tuple(out.shape)} "
                  f"params={n:.2f}M (trainable {nt:.2f}M)")
        except Exception as e:
            print(f"[audio] {v:<28} LOI: {type(e).__name__}: {e}")

    # 3) Fusion voi 2 model mac dinh
    face = build_model("face", variant="resnet50_gray", num_classes=10,
                       pretrained=False).eval()
    audio = build_model("audio", variant="cnn_mel_4blocks",
                        num_classes=10).eval()
    with torch.no_grad():
        f_out = face(torch.randn(2, 1, 48, 48))
        a_out = audio(torch.randn(2, 1, 128, 128))
    print(f"\n[face] logits: {tuple(f_out.shape)} (ky vong [2,10])")
    print(f"[audio] logits: {tuple(a_out.shape)} (ky vong [2,10])")
    pf = torch.softmax(f_out, dim=-1)
    pa = torch.softmax(a_out, dim=-1)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    print(f"[fusion] probs_fused: {tuple(fused.shape)} "
          f"(ky vong [2,10] dong nhat 2 nhanh)")
    loss_fn = build_loss()
    loss = loss_fn(f_out, torch.tensor([3, 4]))
    print(f"[loss] CrossEntropy chay duoc: {float(loss):.4f}")
    print("[models] done.")


if __name__ == "__main__":
    main()
