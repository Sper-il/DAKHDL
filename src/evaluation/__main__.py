"""Danh gia 1 nhanh tren val/test bang checkpoint da train.

Dung:
  python -m src.evaluation --branch face \
      --ckpt models/checkpoints/face/best.pt \
      --val-csv data/splits/face_hq_val.csv \
      --test-csv data/splits/face_hq_test.csv \
      --out results/baseline/face_metrics.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_model(branch: str, ckpt_path: str, device: str,
               variant: str | None = None):
    """Dung model + load trong so (state_dict thuan)."""
    import yaml

    from src.models.architecture import build_model

    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    cfg = mc[branch]
    variant = variant or cfg.get("variant")
    model = build_model(branch, variant=variant,
                        num_classes=cfg.get("num_classes", 10),
                        pretrained=False,
                        dropout=cfg.get("dropout", 0.3),
                        wav2vec2_cfg=cfg.get("wav2vec2"))
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    all_pred, all_true = [], []
    for batch in loader:
        x = None
        for key in ("image", "mel", "waveform"):
            if key in batch:
                x = batch[key]
                break
        y = batch["label"]
        logits = model(x.to(device))
        all_pred += logits.argmax(dim=-1).cpu().tolist()
        all_true += y.tolist()
    return np.array(all_true), np.array(all_pred)


def main():
    ap = argparse.ArgumentParser(description="Danh gia 1 nhanh tren val/test")
    ap.add_argument("--branch", choices=["face", "audio"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--variant", default=None,
                    help="Ghi de variant trong config (phai khop checkpoint)")
    ap.add_argument("--out", default=None, help="Ghi metrics ra JSON")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    import yaml

    from src.data.dataloaders import build_audio_loader, build_face_loader
    from src.data.transforms import build_val_face_transform
    from src.evaluation.metrics import compute_metrics, format_report
    from src.models.architecture import RAW_WAVEFORM_VARIANTS

    with open("configs/data_config.yaml", encoding="utf-8") as f:
        dc = yaml.safe_load(f)
    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)

    variant = args.variant or mc[args.branch].get("variant")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"device={device}  variant={variant}  ckpt={args.ckpt}")

    model = load_model(args.branch, args.ckpt, device, variant=variant)
    bs = args.batch_size or dc[args.branch]["batch_size"]
    nw = dc[args.branch].get("num_workers", 4)

    if args.branch == "face":
        def mk(p):
            return build_face_loader(p, batch_size=bs, shuffle=False,
                                     num_workers=nw,
                                     transform=build_val_face_transform())
    else:
        raw_wav = variant in RAW_WAVEFORM_VARIANTS
        mode = "waveform" if raw_wav else "mel"
        wsec = mc["audio"].get("wav2vec2", {}).get("waveform_sec", 1.0)

        def mk(p):
            return build_audio_loader(p, batch_size=bs, shuffle=False,
                                      num_workers=nw, mode=mode,
                                      waveform_sec=wsec)

    results = {"branch": args.branch, "variant": variant, "ckpt": args.ckpt}
    for split, csv_path in [("val", args.val_csv), ("test", args.test_csv)]:
        loader = mk(csv_path)
        yt, yp = predict(model, loader, device)
        m = compute_metrics(yt, yp)
        results[split] = m
        print(format_report(f"{args.branch.upper()} - {split.upper()}", m))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        logger.info(f"da ghi {out}")

    for split in ("val", "test"):
        m = results[split]
        logger.info(f"{args.branch} {split}: acc={m['accuracy']:.4f} "
                    f"f1_macro={m['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
