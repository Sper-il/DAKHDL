"""Random search siêu tham số cho 1 nhánh (face | audio).

Mục tiêu theo yêu cầu đề tài:
  - 5 siêu tham số, mỗi siêu tham số 5 giá trị  ->  5^5 = 3125 tổ hợp
  - Mỗi trial train 20 epoch (early stopping riêng)
  - Chọn cấu hình tốt nhất theo ``val_f1_macro`` (không đụng tới test)

Kết quả ghi vào ``trials.csv`` ngay sau mỗi trial -> Colab bị kill vẫn giữ
được phần đã chạy, và có thể resume bằng ``--resume-trials``.

CLI:
    python -m src.training.tuner --branch face \
        --space configs/tuning_space.yaml --trials 30 \
        --train-csv data/splits/face_hq_train.csv \
        --val-csv data/splits/face_hq_val.csv
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import random
import time
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Cot cua trials.csv — thu tu giu de doc lai
TRIAL_FIELDS = [
    "trial_id", "variant", "learning_rate", "weight_decay", "dropout",
    "label_smoothing", "class_weight_power", "spec_augment_prob",
    "batch_size", "epochs", "val_f1_macro", "val_acc", "val_loss",
    "train_time_s", "best_epoch", "status", "error",
]

# Siêu tham số tùy theo nhánh (4 cái cho mỗi nhánh — theo yêu cầu mới 2026-12-08)
BRANCH_HP = {
    "face": ["learning_rate", "weight_decay", "dropout", "label_smoothing"],
    "audio": ["learning_rate", "weight_decay", "dropout",
              "spec_augment_prob"],
}


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------

def sample_hyperparameters(space: dict, hp_names: list[str],
                           rng: random.Random) -> dict:
    """Chon ngau nhien 1 gia tri cho tung siêu tham số trong space."""
    hp_space = space.get("hyperparameters", {})
    out = {}
    for name in hp_names:
        values = hp_space.get(name)
        if not values:
            raise KeyError(f"Thieu siêu tham số '{name}' trong tuning space")
        out[name] = rng.choice(values)
    return out


def build_grid_plan(space: dict, hp_names: list[str],
                    max_trials: int | None = None) -> list[dict]:
    """Sinh danh sach trial theo LUOI (grid) -- thu het to hop.

    Voi 4 sieu tham so x 4 gia tri = 4^4 = 256 to hop. Khong random:
    moi to hop co 1 gia tri, khong trung lap -> ket qua *deterministic*
    (chay lai van ra cung tap hop, khac voi random search).

    `max_trials` (None = khong gioi han) dung de chay *subset* khi
    Colab gioi han thoi gian.
    """
    hp_space = space.get("hyperparameters", {})
    lists = []
    for name in hp_names:
        values = list(hp_space.get(name) or [])
        if not values:
            raise KeyError(f"Thieu sieu tham so '{name}' trong tuning space")
        lists.append(values)

    trials = []
    for combo in itertools.product(*lists):
        hp = dict(zip(hp_names, combo))
        hp["_trial_id"] = len(trials) + 1
        trials.append(hp)
        if max_trials and len(trials) >= max_trials:
            break
    return trials


def build_trial_plan(space: dict, hp_names: list[str], n_trials: int,
                     seed: int = 42, search: str = "random") -> list[dict]:
    """Sinh danh sach trial.

    - ``search='grid'``   -> thu het to hop (deterministic).
    - ``search='random'`` -> chon ngau nhien `n_trials` to hop (co seed ->
      reproducible).
    """
    if search == "grid":
        return build_grid_plan(space, hp_names, max_trials=n_trials or None)
    rng = random.Random(seed)
    trials = []
    for i in range(n_trials):
        hp = sample_hyperparameters(space, hp_names, rng)
        hp["_trial_id"] = i + 1
        trials.append(hp)
    return trials


# --------------------------------------------------------------------------
# Trial CSV
# --------------------------------------------------------------------------

class TrialLogger:
    """Ghi/đọc ``trials.csv``. Ghi ngay sau mỗi trial (an toàn khi bị kill)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write_header(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TRIAL_FIELDS).writeheader()

    def append(self, row: dict):
        exists = self.path.exists() and self.path.stat().st_size > 0
        if not exists:
            self._write_header()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=TRIAL_FIELDS)
            w.writerow({k: row.get(k, "") for k in TRIAL_FIELDS})

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def done_trial_ids(self) -> set[int]:
        """Các trial đã hoàn tất (status='ok') -> bỏ qua khi resume."""
        out = set()
        for r in self.read():
            if r.get("status") == "ok":
                try:
                    out.add(int(r["trial_id"]))
                except (TypeError, ValueError):
                    pass
        return out


# --------------------------------------------------------------------------
# Trainer cho 1 trial
# --------------------------------------------------------------------------

def _count_classes(csv_path: str | Path) -> list[int]:
    """Đếm số mẫu mỗi lớp trong manifest train -> trọng số lớp."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    label_col = "label" if "label" in df.columns else "emotion"
    counts = df[label_col].value_counts().sort_index()
    return [int(counts.get(i, 0)) for i in range(int(counts.index.max()) + 1)]


def run_trial(branch: str, hp: dict, space: dict, args, run_root: Path,
              variant: str) -> dict:
    """Train 1 trial, tra ve 1 dong ket qua cho trials.csv."""
    import torch
    from src.data.dataloaders import build_face_loader, build_audio_loader
    from src.data.transforms import (build_train_face_transform,
                                     build_val_face_transform)
    from src.data.audio_transforms import SpecAugment
    from src.models.architecture import build_model, RAW_WAVEFORM_VARIANTS
    from src.training.trainer import Trainer

    hp_names = BRANCH_HP[branch]
    trial_id = hp["_trial_id"]

    # ---- tối ưu công suất (TF32, cudnn.benchmark) ----
    optimize = bool(getattr(args, "optimize_perf", False))
    if optimize:
        from src.training.colab_perf import setup_colab_perf
        setup_colab_perf(enable_compile=False)   # compile xử lý riêng

    # ---- model ----
    model_cfg = load_yaml(args.model_config)
    branch_cfg = model_cfg[branch]
    # `input_size` / `dropout` PHẢI khớp checkpoint đã train -> đọc từ
    # `model_config.yaml` (mặt = 96x96, checkpoint 20261202-055803).
    model = build_model(
        branch, variant=variant,
        num_classes=branch_cfg.get("num_classes", 10),
        pretrained=branch_cfg.get("pretrained", True),
        dropout=float(hp.get("dropout", 0.3)),
        input_size=int(branch_cfg.get("input_size", 48)),
        wav2vec2_cfg=branch_cfg.get("wav2vec2"))

    # Thang lớp của model — dùng để lọc mẫu có nhãn ngoài thang (vd 10 -> 7 lớp)
    so_lop = int(branch_cfg.get("num_classes", 10))

    # ---- data ----
    bs = int(hp.get("batch_size", args.batch_size))
    nw = args.num_workers
    if branch == "face":
        train_loader = build_face_loader(
            args.train_csv, batch_size=bs, shuffle=True, num_workers=nw,
            transform=build_train_face_transform(), num_classes=so_lop)
        val_loader = build_face_loader(
            args.val_csv, batch_size=bs, shuffle=False, num_workers=nw,
            transform=build_val_face_transform(), num_classes=so_lop)
    else:
        raw_wav = variant in RAW_WAVEFORM_VARIANTS
        mode = "waveform" if raw_wav else "mel"
        wsec = branch_cfg.get("wav2vec2", {}).get("waveform_sec", 1.0)
        train_tf = (None if raw_wav else
                    SpecAugment(p=float(hp.get("spec_augment_prob", 0.5))))
        train_loader = build_audio_loader(
            args.train_csv, batch_size=bs, shuffle=True, num_workers=nw,
            transform=train_tf, mode=mode, waveform_sec=wsec, num_classes=so_lop)
        val_loader = build_audio_loader(
            args.val_csv, batch_size=bs, shuffle=False, num_workers=nw,
            mode=mode, waveform_sec=wsec, num_classes=so_lop)

    # ---- class counts (cho class_weight_power) ----
    class_counts = _count_classes(args.train_csv) \
        if float(hp.get("class_weight_power", 0.0)) > 0 else None

    # ---- trainer ----
    run_dir = run_root / f"trial_{trial_id:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"

    # KHONG dung torch.compile o day: compile mat 1-2 phut/lan, lai chay
    # 30 trial -> lai phi ~60 phut ma khong hieu loi. Compile chi ap dung
    # cho FINAL train (chay 1 lan) trong src/training/baseline.py.
    trainer = Trainer(
        model, train_loader, val_loader,
        lr=float(hp["learning_rate"]),
        weight_decay=float(hp["weight_decay"]),
        epochs=args.epochs,
        patience=args.patience,
        grad_clip=args.grad_clip,
        ckpt_dir=ckpt_dir, run_dir=run_dir, seed=args.seed,
        mixed_precision=True,
        label_smoothing=float(hp.get("label_smoothing", 0.0)),
        class_weight_power=float(hp.get("class_weight_power", 0.0)),
        class_counts=class_counts,
        channels_last=optimize,
        hyperparameters={k: v for k, v in hp.items() if not k.startswith("_")})

    t0 = time.time()
    trainer.fit()
    elapsed = time.time() - t0

    best = max(trainer.history, key=lambda h: h["val_f1_macro"]) \
        if trainer.history else {}
    row = {k: hp.get(k, "") for k in TRIAL_FIELDS}
    row.update({
        "trial_id": trial_id,
        "variant": variant,
        "batch_size": bs,
        "epochs": args.epochs,
        "val_f1_macro": round(float(best.get("val_f1_macro", 0.0)), 6),
        "val_acc": round(float(best.get("val_acc", 0.0)), 6),
        "val_loss": round(float(best.get("val_loss", 0.0)), 6),
        "train_time_s": round(elapsed, 1),
        "best_epoch": best.get("epoch", ""),
        "status": "ok",
        "error": "",
    })
    # ghi them hyperparameter chua co trong row (spec_augment_prob...)
    for k in hp:
        if k not in row and not k.startswith("_"):
            row[k] = hp[k]
    return row


# --------------------------------------------------------------------------
# Hàm chính
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Hàm chính
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Tạo parser CLI (tách riêng để test được mà không chạy train)."""
    p = argparse.ArgumentParser(
        description="Tìm siêu tham số: grid search (4 HP x 4 giá trị = 256 tổ hợp) "
                    "hoặc random search, 15 epoch/trial")
    p.add_argument("--branch", choices=["face", "audio"], required=True)
    p.add_argument("--space", default="configs/tuning_space.yaml")
    p.add_argument("--model-config", default="configs/model_config.yaml")
    p.add_argument("--train-csv", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--search", choices=["grid", "random"], default="grid",
                   help="grid = thu het to hop (4^4 = 256, deterministic); "
                        "random = chon ngau nhien --trials to hop")
    p.add_argument("--epochs", type=int, default=15,
                   help="Epoch mỗi trial (mặc định 15 theo yêu cầu)")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--variant", default=None,
                   help="Variant dùng cho tuning (mặc định lấy từ space)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--out-dir", default=None,
                   help="Thư mục lưu trials.csv + plots (mặc định results/tuning/<branch>)")
    p.add_argument("--resume-trials", action="store_true",
                   help="Bỏ qua các trial đã chạy xong (đọc trials.csv)")
    p.add_argument("--optimize-perf", action="store_true",
                   help="Bật tối ưu công suất Colab T4 "
                        "(TF32, channels_last, torch.compile, "
                        "persistent_workers)")
    return p


def main():
    args = build_parser().parse_args()

    space = load_yaml(args.space)
    branch_space = space.get(args.branch, {})
    variants = branch_space.get("model_variants", [])
    if args.variant:
        variant = args.variant
    elif variants:
        variant = variants[0].get("name")
    else:
        raise SystemExit("Không tìm thấy model_variants trong tuning space")
    logger.info(f"branch={args.branch} variant={variant} trials={args.trials} "
                f"search={args.search} epochs/trial={args.epochs}")

    if args.batch_size is None:
        data_cfg = load_yaml("configs/data_config.yaml")
        args.batch_size = data_cfg[args.branch]["batch_size"]

    out_dir = Path(args.out_dir or f"results/tuning/{args.branch}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logger_file = out_dir / "tuner.log"
    fh = logging.FileHandler(logger_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)

    hp_names = BRANCH_HP[args.branch]
    plan = build_trial_plan(branch_space, hp_names, args.trials,
                            seed=args.seed, search=args.search)
    logger.info(f"search={args.search} -> {len(plan)} trial "
                f"({len(hp_names)} HP x "
                f"{len(branch_space['hyperparameters'][hp_names[0]])} gia tri)")

    trial_log = TrialLogger(out_dir / "trials.csv")
    done = trial_log.done_trial_ids() if args.resume_trials else set()

    (out_dir / "tuning_space_used.yaml").write_text(
        yaml.safe_dump({
            "branch": args.branch,
            "variant": variant,
            "search": args.search,
            "trials": len(plan),
            "epochs_per_trial": args.epochs,
            "patience": args.patience,
            "hyperparameters": {k: branch_space["hyperparameters"][k]
                                for k in hp_names},
            "plan": [{k: v for k, v in t.items() if not k.startswith("_")}
                     | {"trial_id": t["_trial_id"]} for t in plan],
        }, allow_unicode=True), encoding="utf-8")

    for hp in plan:
        tid = hp["_trial_id"]
        if tid in done:
            logger.info(f"trial {tid}: đã chạy -> bỏ qua (resume)")
            continue
        logger.info(f"=== trial {tid}/{len(plan)} | "
                    + " ".join(f"{k}={hp[k]}" for k in hp_names) + " ===")
        try:
            row = run_trial(args.branch, hp, branch_space, args, out_dir, variant)
            trial_log.append(row)
            logger.info(f"trial {tid}: val_f1_macro={row['val_f1_macro']:.4f} "
                        f"({row['train_time_s']}s)")
        except Exception as exc:  # noqa: BLE001 - trial lỗi không được dừng cả run
            logger.exception(f"trial {tid}: LỖI -> {exc}")
            row = {k: hp.get(k, "") for k in TRIAL_FIELDS}
            row.update({
                "trial_id": tid, "variant": variant, "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "epochs": args.epochs,
            })
            trial_log.append(row)
            # dọn GPU cache để trial sau không bị OOM do memory còn lại
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ---- tổng kết ----
    rows = [r for r in trial_log.read() if r.get("status") == "ok"]
    if not rows:
        logger.warning("Không có trial nào thành công.")
        return
    rows.sort(key=lambda r: float(r["val_f1_macro"]), reverse=True)
    best = rows[0]
    best_f1 = float(best["val_f1_macro"])
    summary = {
        "branch": args.branch,
        "variant": variant,
        "n_trials_ok": len(rows),
        "best_trial_id": int(best["trial_id"]),
        "best_val_f1_macro": best_f1,
        "best_val_acc": float(best["val_acc"]),
        "best_hyperparameters": {k: best.get(k) for k in hp_names},
        "top5": [
            {"trial_id": r["trial_id"], "val_f1_macro": float(r["val_f1_macro"]),
             **{k: r.get(k) for k in hp_names}}
            for r in rows[:5]
        ],
    }
    (out_dir / "best_config.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"HOAN TAT tuning. Best trial #{best['trial_id']} "
                f"val_f1_macro={best_f1:.4f}")
    logger.info(f"Hyperparameters: "
                + ", ".join(f"{k}={best.get(k)}" for k in hp_names))
    print(f"[tuning] xong. best trial #{best['trial_id']} "
          f"val_f1_macro={best_f1:.4f}")
    print(f"[tuning] best config -> {out_dir / 'best_config.json'}")


if __name__ == "__main__":
    main()
