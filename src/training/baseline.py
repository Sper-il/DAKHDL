"""Baseline & final training cho 1 nhánh (face | audio).

Dùng chung 1 hàm `run_training` với 2 chế độ:
  - ``baseline``: cấu hình mặc định (LR 3e-4, WD 1e-4, dropout 0.3) -> mốc so sánh
  - ``final``:   cấu hình tốt nhất đọc từ ``best_config.json`` của tuner

Yêu cầu đề tài: train 40 epoch, early stopping patience = 10.

CLI:
    python -m src.training.baseline --branch face --mode baseline
    python -m src.training.baseline --branch face --mode final \
        --best-config results/tuning/face/best_config.json
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Siêu tham số được đọc từ best_config.json
HP_KEYS = {
    "face": ["learning_rate", "weight_decay", "dropout", "label_smoothing"],
    "audio": ["learning_rate", "weight_decay", "dropout",
              "spec_augment_prob"],
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_config(branch: str, mode: str, best_config_path: str | None,
                   train_csv: str | None) -> dict:
    """Trả về dict cấu hình cuối cùng cho Trainer.

    mode='baseline' -> lấy learning_rate / weight_decay từ train_config.yaml.
    mode='final'    -> đè siêu tham số thắng từ best_config.json.
    """
    train_cfg = load_yaml("configs/train_config.yaml")
    hp = {
        "learning_rate": float(train_cfg.get("learning_rate", 3e-4)),
        "weight_decay": float(train_cfg.get("weight_decay", 1e-4)),
        "dropout": 0.3,
        "label_smoothing": 0.0,
        "class_weight_power": 0.0,
        "spec_augment_prob": 0.5,
    }
    variant = None
    source = "train_config.yaml (baseline)"

    if mode == "final":
        if not best_config_path:
            raise SystemExit("--mode final cần --best-config "
                             "(file best_config.json từ tuner)")
        p = Path(best_config_path)
        if not p.exists():
            raise SystemExit(f"Không tìm thấy {p}")
        bc = json.loads(p.read_text(encoding="utf-8"))
        for k in HP_KEYS[branch]:
            if k in bc.get("best_hyperparameters", {}):
                v = bc["best_hyperparameters"][k]
                hp[k] = float(v) if v not in ("", None) else hp[k]
        variant = bc.get("variant")
        source = str(p)

    return {"hp": hp, "variant": variant, "source": source}


def run_training(branch: str, mode: str, train_csv: str, val_csv: str,
                 variant: str | None, hp: dict, epochs: int, patience: int,
                 out_dir: str | Path, seed: int = 42,
                 num_workers: int = 4,
                 model_config: str = "configs/model_config.yaml",
                 data_config: str = "configs/data_config.yaml",
                 batch_size: int | None = None,
                 optimize_perf: bool = False) -> Path:
    """Train 1 lần và trả về đường dẫn checkpoint tốt nhất."""
    import torch
    from src.data.dataloaders import build_face_loader, build_audio_loader
    from src.data.transforms import (build_train_face_transform,
                                     build_val_face_transform)
    from src.data.audio_transforms import SpecAugment
    from src.models.architecture import build_model, RAW_WAVEFORM_VARIANTS
    from src.training.trainer import Trainer

    model_cfg = load_yaml(model_config)
    data_cfg = load_yaml(data_config)
    branch_cfg = model_cfg[branch]

    if variant is None:
        variant = branch_cfg.get("variant")
    if not variant:
        raise SystemExit(f"Thiếu variant cho nhánh {branch}")

    model = build_model(branch, variant=variant,
                        num_classes=branch_cfg.get("num_classes", 10),
                        pretrained=branch_cfg.get("pretrained", True),
                        dropout=float(hp.get("dropout", 0.3)),
                        input_size=int(branch_cfg.get("input_size", 48)),
                        wav2vec2_cfg=branch_cfg.get("wav2vec2"))

    # Thang lớp của model — dùng để lọc mẫu có nhãn ngoài thang (vd 10 -> 7 lớp)
    so_lop = int(branch_cfg.get("num_classes", 10))

    if batch_size is None:
        batch_size = data_cfg[branch]["batch_size"]

    if branch == "face":
        train_loader = build_face_loader(
            train_csv, batch_size=batch_size, shuffle=True,
            num_workers=num_workers,
            transform=build_train_face_transform(),
            num_classes=so_lop)
        val_loader = build_face_loader(
            val_csv, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            transform=build_val_face_transform(),
            num_classes=so_lop)
    else:
        raw_wav = variant in RAW_WAVEFORM_VARIANTS
        mode_in = "waveform" if raw_wav else "mel"
        wsec = branch_cfg.get("wav2vec2", {}).get("waveform_sec", 1.0)
        train_tf = (None if raw_wav else
                    SpecAugment(p=float(hp.get("spec_augment_prob", 0.5))))
        train_loader = build_audio_loader(
            train_csv, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, transform=train_tf, mode=mode_in,
            waveform_sec=wsec, num_classes=so_lop)
        val_loader = build_audio_loader(
            val_csv, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, mode=mode_in, waveform_sec=wsec,
            num_classes=so_lop)

    class_counts = None
    if float(hp.get("class_weight_power", 0.0)) > 0:
        import pandas as pd
        df = pd.read_csv(train_csv)
        label_col = "label" if "label" in df.columns else "emotion"
        counts = df[label_col].value_counts().sort_index()
        class_counts = [int(counts.get(i, 0))
                        for i in range(int(counts.index.max()) + 1)]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "logs.txt", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)

    # --- tối ưu công suất Colab T4 ---
    optimize = bool(optimize_perf)
    if optimize:
        from src.training.colab_perf import (compile_model, setup_colab_perf,
                                            to_channels_last)
        setup_colab_perf(enable_compile=False)
        # compile chi o FINAL train (chay 1 lan) -> khong lai phi
        if mode == "final":
            model = compile_model(model, branch)
        model = to_channels_last(model)

    trainer = Trainer(
        model, train_loader, val_loader,
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
        epochs=epochs, patience=patience,
        grad_clip=1.0,
        ckpt_dir=out_dir / "ckpt", run_dir=out_dir, seed=seed,
        mixed_precision=True,
        label_smoothing=float(hp.get("label_smoothing", 0.0)),
        class_weight_power=float(hp.get("class_weight_power", 0.0)),
        class_counts=class_counts,
        channels_last=optimize,
        hyperparameters=dict(hp))

    (out_dir / "config.yaml").write_text(
        yaml.safe_dump({
            "branch": branch, "mode": mode, "variant": variant,
            "epochs": epochs, "patience": patience, "seed": seed,
            "batch_size": batch_size,
            "hyperparameters": hp,
            "train_csv": train_csv, "val_csv": val_csv,
        }, allow_unicode=True), encoding="utf-8")

    logger.info(f"[{mode}/{branch}] variant={variant} hp={hp} "
                f"epochs={epochs} patience={patience} device={trainer.device}")

    best = trainer.fit()
    print(f"[{mode}/{branch}] xong. best checkpoint: {best}")
    print(f"[{mode}/{branch}] run dir: {out_dir}")
    return best


def main():
    p = argparse.ArgumentParser(
        description="Baseline / final training cho 1 nhánh")
    p.add_argument("--branch", choices=["face", "audio"], required=True)
    p.add_argument("--mode", choices=["baseline", "final"], default="baseline")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--test-csv", default=None)
    p.add_argument("--epochs", type=int, default=40,
                   help="Tổng epoch train (yêu cầu đề tài: 40)")
    p.add_argument("--patience", type=int, default=10,
                   help="Early stopping: dừng nếu 10 epoch không cải thiện")
    p.add_argument("--variant", default=None)
    p.add_argument("--best-config", default=None,
                   help="best_config.json từ tuner (bắt buộc cho --mode final)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimize-perf", action="store_true",
                   help="Bật tối ưu công suất Colab T4 (TF32, channels_last, "
                        "torch.compile cho final train, persistent_workers)")
    args = p.parse_args()

    cfg = resolve_config(args.branch, args.mode, args.best_config,
                          args.train_csv)
    out_dir = args.out_dir or f"results/runs/{args.mode}_{args.branch}"
    run_training(branch=args.branch, mode=args.mode,
                 train_csv=args.train_csv, val_csv=args.val_csv,
                 variant=args.variant or cfg["variant"],
                 hp=cfg["hp"], epochs=args.epochs, patience=args.patience,
                 out_dir=out_dir, seed=args.seed,
                 num_workers=args.num_workers,
                 batch_size=args.batch_size,
                 optimize_perf=args.optimize_perf)


if __name__ == "__main__":
    main()
