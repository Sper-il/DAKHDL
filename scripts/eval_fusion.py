"""Fusion 2 nhanh (mat + tieng) va danh gia tren val/test.

Yeu cau: 2 checkpoint da train (face/audio), cung split val/test.
Tu tinh trong so w_face/tien tren val (tune_on_val), roi danh gia tren test.

Dung:
  python scripts/eval_fusion.py \
      --face-ckpt models/checkpoints/face/best.pt \
      --audio-ckpt models/checkpoints/audio/best.pt \
      --out results/baseline/fusion_metrics.json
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


@torch.no_grad()
def predict_probs(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Tra ve (y_true, probs) voi probs shape [N, n_classes]."""
    all_probs, all_true = [], []
    for batch in loader:
        x = batch["image"] if "image" in batch else batch["mel"]
        y = batch["label"]
        logits = model(x.to(device))
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        all_true += y.tolist()
    return np.array(all_true), np.concatenate(all_probs, axis=0)


def fuse(pf: np.ndarray, pa: np.ndarray, w_face: float) -> np.ndarray:
    """Trộn xác suất 2 nhánh, sau khi cắt về cùng số lớp."""
    n = min(pf.shape[1], pa.shape[1])
    pf = pf[:, :n]
    pa = pa[:, :n]
    pf = pf / pf.sum(axis=1, keepdims=True).clip(1e-8)
    pa = pa / pa.sum(axis=1, keepdims=True).clip(1e-8)
    out = w_face * pf + (1 - w_face) * pa
    return out / out.sum(axis=1, keepdims=True).clip(1e-8)


def main():
    ap = argparse.ArgumentParser(description="Danh gia fusion mat + tieng")
    ap.add_argument("--face-ckpt", required=True)
    ap.add_argument("--audio-ckpt", required=True)
    ap.add_argument("--val-csv-face", default="data/splits/face_hq_val.csv")
    ap.add_argument("--val-csv-audio", default="data/splits/audio_wav_hq_val.csv")
    ap.add_argument("--test-csv-face", default="data/splits/face_hq_test.csv")
    ap.add_argument("--test-csv-audio", default="data/splits/audio_wav_hq_test.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import yaml

    from src.data.dataloaders import build_audio_loader, build_face_loader
    from src.data.transforms import build_val_face_transform
    from src.evaluation.metrics import compute_metrics, format_report
    from src.evaluation.__main__ import load_model

    with open("configs/data_config.yaml", encoding="utf-8") as f:
        dc = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    face_model = load_model("face", args.face_ckpt, device)
    audio_model = load_model("audio", args.audio_ckpt, device)

    def mk_face(p):
        return build_face_loader(p, batch_size=dc["face"]["batch_size"],
                                 shuffle=False,
                                 num_workers=dc["face"].get("num_workers", 4),
                                 transform=build_val_face_transform())

    def mk_audio(p):
        return build_audio_loader(p, batch_size=dc["audio"]["batch_size"],
                                  shuffle=False,
                                  num_workers=dc["audio"].get("num_workers", 4))

    # Tai xac suat 1 lan cho moi split
    data = {}
    for split, (fc, ac) in {
        "val": (args.val_csv_face, args.val_csv_audio),
        "test": (args.test_csv_face, args.test_csv_audio),
    }.items():
        yt_f, pf = predict_probs(face_model, mk_face(fc), device)
        yt_a, pa = predict_probs(audio_model, mk_audio(ac), device)
        assert (yt_f == yt_a).all(), "Thu tu mau val/test 2 nhanh khac nhau!"
        data[split] = (yt_f, pf, pa)
        logger.info(f"{split}: {len(yt_f)} mau")

    # Tune w_face tren val
    yt_v, pf_v, pa_v = data["val"]
    best_w, best_f1 = 0.5, -1.0
    for w in np.arange(0.0, 1.01, 0.05):
        pred = fuse(pf_v, pa_v, float(w)).argmax(axis=1)
        f1 = compute_metrics(yt_v, pred)["f1_macro"]
        if f1 > best_f1:
            best_w, best_f1 = float(w), f1
    logger.info(f"w_face toi uu tren val = {best_w:.2f} (f1_macro={best_f1:.4f})")

    results = {"w_face": best_w, "tuned_on": "val"}
    for split in ("val", "test"):
        yt, pf, pa = data[split]
        fused = fuse(pf, pa, best_w)
        pred = fused.argmax(axis=1)
        m = compute_metrics(yt, pred)
        results[split] = m
        print(format_report(f"FUSION - {split.upper()}", m))

    # So sanh 3 phuong an tren test
    yt_t, pf_t, pa_t = data["test"]
    variants = {
        "face_only": pf_t.argmax(axis=1),
        "audio_only": pa_t.argmax(axis=1),
        "fusion": fuse(pf_t, pa_t, best_w).argmax(axis=1),
    }
    results["test_variants"] = {}
    print("\n===== SO SANH TREN TEST =====")
    print(f"  {'phuong an':<14}{'acc':>9}{'F1-macro':>11}")
    for name, pred in variants.items():
        m = compute_metrics(yt_t, pred)
        results["test_variants"][name] = {
            "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
        print(f"  {name:<14}{m['accuracy']:>9.4f}{m['f1_macro']:>11.4f}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        logger.info(f"da ghi {out}")


if __name__ == "__main__":
    main()
