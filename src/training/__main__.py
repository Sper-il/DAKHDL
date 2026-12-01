"""CLI train 1 nhánh: face hoặc audio.

Ví dụ:
  python -m src.training --branch face \
      --train-csv data/splits/face_hq_train.csv \
      --val-csv data/splits/face_hq_val.csv \
      --epochs 30 --variant resnet50_gray
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_file_handler(log_path: Path) -> None:
    """Ghi log ra file (skill: logs.txt trong run dir)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)


def main():
    parser = argparse.ArgumentParser(description="Train emotion-fusion 1 nhánh")
    parser.add_argument("--branch", choices=["face", "audio"], required=True)
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--train-csv", default=None, help="Manifest CSV train")
    parser.add_argument("--val-csv", default=None, help="Manifest CSV val")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--variant", default=None,
                        help="Ghi de variant trong config (vd: vit_small_gray)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Ghi de seed trong config")
    parser.add_argument("--resume", default=None,
                        help="Resume tu checkpoint (vd: models/checkpoints/face/last.pt)")
    parser.add_argument("--run-dir", default=None,
                        help="Thu muc run (mac dinh results/runs/<ts>_<branch>)")
    parser.add_argument("--sanity", action="store_true",
                        help="Chi overfit 1 batch nho de kiem tra")
    args = parser.parse_args()

    if not args.train_csv or not args.val_csv:
        print("[training] thieu --train-csv va --val-csv.")
        print("Ví dụ: python -m src.training --branch face "
              "--train-csv data/splits/face_hq_train.csv "
              "--val-csv data/splits/face_hq_val.csv")
        return

    train_cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    model_cfg = load_yaml(args.model_config)

    seed = args.seed if args.seed is not None else train_cfg.get("seed", 42)

    import torch
    from src.data.dataloaders import build_face_loader, build_audio_loader
    from src.data.transforms import (build_train_face_transform,
                                     build_val_face_transform)
    from src.data.audio_transforms import build_train_audio_transform
    from src.models.architecture import (build_model,
                                         RAW_WAVEFORM_VARIANTS)
    from src.training.trainer import Trainer

    branch_cfg = model_cfg[args.branch]
    variant = args.variant or branch_cfg.get("variant")
    if not variant:
        raise SystemExit(f"Thieu variant cho nhanh {args.branch}. "
                         f"Them vao configs/model_config.yaml hoac dung --variant.")

    model = build_model(args.branch,
                        variant=variant,
                        num_classes=branch_cfg.get("num_classes", 10),
                        pretrained=branch_cfg.get("pretrained", True),
                        dropout=branch_cfg.get("dropout", 0.3),
                        wav2vec2_cfg=branch_cfg.get("wav2vec2"))

    if args.branch == "face":
        bs = data_cfg["face"]["batch_size"]
        nw = 0 if args.sanity else data_cfg["face"].get("num_workers", 4)
        train_loader = build_face_loader(
            args.train_csv, batch_size=bs if not args.sanity else 8,
            shuffle=True, num_workers=nw,
            transform=build_train_face_transform())
        val_loader = build_face_loader(
            args.val_csv, batch_size=bs if not args.sanity else 8,
            shuffle=False, num_workers=nw,
            transform=build_val_face_transform())
    else:
        # Wav2Vec2 nhanh waveform tho, khong qua mel
        raw_wav = variant in RAW_WAVEFORM_VARIANTS
        mode = "waveform" if raw_wav else "mel"
        wsec = branch_cfg.get("wav2vec2", {}).get("waveform_sec", 1.0)
        bs = data_cfg["audio"]["batch_size"]
        nw = 0 if args.sanity else data_cfg["audio"].get("num_workers", 4)
        train_loader = build_audio_loader(
            args.train_csv, batch_size=bs if not args.sanity else 8,
            shuffle=True, num_workers=nw,
            transform=None if raw_wav else build_train_audio_transform(),
            mode=mode, waveform_sec=wsec)
        val_loader = build_audio_loader(
            args.val_csv, batch_size=bs if not args.sanity else 8,
            shuffle=False, num_workers=nw, mode=mode, waveform_sec=wsec)

    if args.sanity:
        # Sanity: chi lay 32 mau train + 16 mau val de chay nhanh tren CPU
        try:
            train_loader.dataset.df = train_loader.dataset.df.head(
                32).reset_index(drop=True)
            val_loader.dataset.df = val_loader.dataset.df.head(
                16).reset_index(drop=True)
        except Exception:
            pass

    # --- Run dir: results/runs/<ts>_<branch> (skill convention) ---
    ts = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = Path(args.run_dir) if args.run_dir else \
        Path("results/runs") / f"{ts}_{args.branch}"
    run_dir.mkdir(parents=True, exist_ok=True)
    add_file_handler(run_dir / "logs.txt")

    ckpt_dir = Path(train_cfg.get("checkpoint_dir",
                                  "models/checkpoints")) / args.branch

    trainer = Trainer(model, train_loader, val_loader,
                      lr=train_cfg.get("learning_rate", 3e-4),
                      weight_decay=train_cfg.get("weight_decay", 1e-4),
                      epochs=args.epochs or (2 if args.sanity
                                           else train_cfg.get("epochs", 30)),
                      patience=train_cfg.get("early_stopping", {}).get(
                          "patience", 7),
                      grad_clip=train_cfg.get("gradient_clipping", 1.0),
                      ckpt_dir=ckpt_dir, run_dir=run_dir, seed=seed,
                      mixed_precision=train_cfg.get("mixed_precision", True))

    if args.resume:
        trainer.resume_from(args.resume)

    # Luu config reproduce
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump({"branch": args.branch, "variant": variant,
                        "seed": seed, "train": train_cfg,
                        "data": data_cfg, "model": branch_cfg,
                        "train_csv": args.train_csv,
                        "val_csv": args.val_csv},
                       allow_unicode=True),
        encoding="utf-8")

    logger.info(f"branch={args.branch} variant={variant} seed={seed} "
                f"device={trainer.device} amp={trainer.use_amp} "
                f"run_dir={run_dir}")

    best = trainer.fit()
    print(f"[training] xong nhanh {args.branch}. Best: {best}")
    print(f"[training] run dir: {run_dir}")


if __name__ == "__main__":
    main()
