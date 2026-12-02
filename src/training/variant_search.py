"""So sánh các model variant với cấu hình tốt nhất → chọn model tốt nhất.

Sau khi tuner tìm ra cấu hình thắng, chạy mỗi variant trong
``configs/tuning_space.yaml`` một số epoch ngắn (mặc định 5) với đúng cấu
hình đó, rồi chọn variant có ``val_f1_macro`` cao nhất.

Kết quả: ``variant_comparison.csv`` + ``best_variant.json``.

CLI:
    python -m src.training.variant_search --branch face \
        --best-config results/tuning/face/best_config.json \
        --train-csv data/splits/face_hq_train.csv \
        --val-csv data/splits/face_hq_val.csv --epochs 5
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FIELDS = ["variant", "val_f1_macro", "val_acc", "val_loss", "best_epoch",
           "train_time_s", "status", "error"]


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser(
        description="So sánh model variant với cấu hình tốt nhất")
    p.add_argument("--branch", choices=["face", "audio"], required=True)
    p.add_argument("--best-config", required=True,
                   help="best_config.json từ tuner")
    p.add_argument("--space", default="configs/tuning_space.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--epochs", type=int, default=5,
                   help="Epoch ngắn cho mỗi variant (mặc định 5)")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--only", default=None,
                   help="Chỉ thử các variant cách nhau bằng dấu phẩy")
    p.add_argument("--optimize-perf", action="store_true",
                   help="Bật tối ưu công suất Colab T4")
    args = p.parse_args()

    space = load_yaml(args.space)[args.branch]
    variants = [v["name"] for v in space.get("model_variants", [])]
    if args.only:
        keep = {s.strip() for s in args.only.split(",") if s.strip()}
        variants = [v for v in variants if v in keep]
    if not variants:
        raise SystemExit("Không có variant nào để thử")

    bc = json.loads(Path(args.best_config).read_text(encoding="utf-8"))
    hp = dict(bc.get("best_hyperparameters", {}))
    hp = {k: (float(v) if v not in ("", None) else v) for k, v in hp.items()}

    out_dir = Path(args.out_dir or f"results/tuning/{args.branch}/variants")
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "variant_search.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)

    csv_path = out_dir / "variant_comparison.csv"
    rows: list[dict] = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    from src.training.baseline import run_training

    for variant in variants:
        logger.info(f"=== variant: {variant} ({args.epochs} epoch) ===")
        t0 = time.time()
        try:
            run_training(branch=args.branch, mode="variant",
                         train_csv=args.train_csv, val_csv=args.val_csv,
                         variant=variant, hp=hp, epochs=args.epochs,
                         patience=args.patience,
                         out_dir=out_dir / variant, seed=args.seed,
                         num_workers=args.num_workers,
                         batch_size=args.batch_size,
                         optimize_perf=args.optimize_perf)
            m = json.loads((out_dir / variant / "metrics.json")
                           .read_text(encoding="utf-8"))
            best = m.get("best", {})
            row = {
                "variant": variant,
                "val_f1_macro": round(float(best.get("val_f1_macro", 0)), 6),
                "val_acc": round(float(best.get("val_accuracy", 0)), 6),
                "val_loss": round(float(best.get("val_loss", 0)), 6),
                "best_epoch": best.get("epoch", ""),
                "train_time_s": round(time.time() - t0, 1),
                "status": "ok", "error": "",
            }
            logger.info(f"variant {variant}: F1={row['val_f1_macro']:.4f}")
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"variant {variant} lỗi: {exc}")
            row = {"variant": variant, "val_f1_macro": "", "val_acc": "",
                   "val_loss": "", "best_epoch": "",
                   "train_time_s": round(time.time() - t0, 1),
                   "status": "error",
                   "error": f"{type(exc).__name__}: {exc}"[:200]}
        rows = [r for r in rows if r.get("variant") != variant]
        rows.append(row)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})

    ok = [r for r in rows if r.get("status") == "ok"
          and r.get("val_f1_macro") not in ("", None)]
    if not ok:
        logger.warning("Không variant nào train thành công.")
        return
    ok.sort(key=lambda r: float(r["val_f1_macro"]), reverse=True)
    best = ok[0]
    best_f1 = float(best["val_f1_macro"])
    result = {
        "branch": args.branch,
        "best_variant": best["variant"],
        "best_val_f1_macro": best_f1,
        "best_val_acc": float(best["val_acc"]),
        "hyperparameters": hp,
        "comparison": [{"variant": r["variant"],
                        "val_f1_macro": float(r["val_f1_macro"])}
                       for r in ok],
    }
    (out_dir / "best_variant.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"BEST variant: {best['variant']} F1={best_f1:.4f}")
    print(f"[variant_search] best = {best['variant']} "
          f"(val_f1_macro={best_f1:.4f})")
    print(f"[variant_search] -> {out_dir / 'best_variant.json'}")


if __name__ == "__main__":
    main()
