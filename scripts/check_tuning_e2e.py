"""Kiem tra end-to-end: tuner -> variant_search -> baseline -> tuning_report.

Chay tren subset nho (CPU) de kiem tra pipeline khong loi.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "results" / "_e2e_tuning"


def main() -> int:
    global OK
    OK = True
    branch = sys.argv[1] if len(sys.argv) > 1 else "face"
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)

    # --- subset nho ---
    if branch == "face":
        train_csv = "data/splits/face_hq_train.csv"
        val_csv = "data/splits/face_hq_val.csv"
        space = "configs/tuning_space.yaml"
    else:
        train_csv = "data/splits/audio_wav_hq_train.csv"
        val_csv = "data/splits/audio_wav_hq_val.csv"
        space = "configs/tuning_space.yaml"

    small_train = WORK / "train.csv"
    small_val = WORK / "val.csv"
    for src, dst, n in ((train_csv, small_train, 40),
                        (val_csv, small_val, 20)):
        df = pd.read_csv(src)
        # lay deu cac lop neu duoc
        label_col = "label" if "label" in df.columns else "emotion"
        try:
            df = df.groupby(label_col, group_keys=False).head(
                max(1, n // df[label_col].nunique()))
        except Exception:
            df = df.head(n)
        df.to_csv(dst, index=False)
        print(f"[subset] {src} -> {dst} ({len(df)} mau, "
              f"{df[label_col].nunique()} lop)")

    # --- 1. tuner ---
    print("\n=== [1/4] tuner ===")
    r = subprocess.run(
        [sys.executable, "-m", "src.training.tuner",
         "--branch", branch, "--space", space,
         "--train-csv", str(small_train), "--val-csv", str(small_val),
         "--trials", "2", "--epochs", "1", "--patience", "1",
         "--batch-size", "8", "--num-workers", "0",
         "--out-dir", str(WORK / "tuning")],
        cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-4000:])
        OK = False
        return 1

    trials_csv = WORK / "tuning" / "trials.csv"
    assert trials_csv.exists(), "thieu trials.csv"
    print(f"[OK] trials.csv: {trials_csv}")

    best_cfg = WORK / "tuning" / "best_config.json"
    assert best_cfg.exists(), "thieu best_config.json"
    print(f"[OK] best_config.json:\n{best_cfg.read_text(encoding='utf-8')}")

    # --- 2. variant search (chi 1 variant de nhanh) ---
    print("\n=== [2/4] variant_search ===")
    only = "resnet50_gray" if branch == "face" else "cnn_mel_4blocks"
    r = subprocess.run(
        [sys.executable, "-m", "src.training.variant_search",
         "--branch", branch, "--best-config", str(best_cfg),
         "--train-csv", str(small_train), "--val-csv", str(small_val),
         "--epochs", "1", "--patience", "1", "--batch-size", "8",
         "--num-workers", "0", "--only", only,
         "--out-dir", str(WORK / "variants")],
        cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-4000:])
        OK = False
        return 1
    print(f"[OK] variant_comparison.csv: "
          f"{(WORK / 'variants' / 'variant_comparison.csv').exists()}")

    # --- 3. baseline + final ---
    print("\n=== [3/4] baseline / final ===")
    for mode, extra in (("baseline", []),
                        ("final", ["--best-config", str(best_cfg)])):
        r = subprocess.run(
            [sys.executable, "-m", "src.training.baseline",
             "--branch", branch, "--mode", mode,
             "--train-csv", str(small_train), "--val-csv", str(small_val),
             "--epochs", "2", "--patience", "1", "--batch-size", "8",
             "--num-workers", "0",
             "--out-dir", str(WORK / mode)] + extra,
            cwd=ROOT, capture_output=True, text=True)
        print(f"--- {mode} ---")
        print(r.stdout[-1500:])
        if r.returncode != 0:
            print("STDERR:", r.stderr[-4000:])
            OK = False
            return 1
        mj = WORK / mode / "metrics.json"
        assert mj.exists(), f"thieu {mj}"
        m = json.loads(mj.read_text(encoding="utf-8"))
        print(f"[OK] {mode}: best={m['best']} hp={m.get('hyperparameters')}")

    # --- 4. tuning report ---
    print("\n=== [4/4] tuning_report ===")
    r = subprocess.run(
        [sys.executable, "-m", "src.evaluation.tuning_report",
         "--branch", branch,
         "--trials-csv", str(trials_csv),
         "--out-dir", str(WORK / "tuning"),
         "--baseline-dir", str(WORK / "baseline"),
         "--final-dir", str(WORK / "final")],
        cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print("STDERR:", r.stderr[-4000:])
        OK = False
        return 1

    plots = list((WORK / "tuning" / "plots").glob("*.png"))
    html = WORK / "tuning" / "tuning_report.html"
    print(f"[OK] {len(plots)} bieu do: {[p.name for p in plots]}")
    print(f"[OK] html: {html.exists()} ({html.stat().st_size if html.exists() else 0} bytes)")
    if not plots or not html.exists():
        OK = False

    print("\n" + ("=" * 60))
    print("KẾT QUẢ: " + ("PASS ✅" if OK else "FAIL ❌"))
    return 0 if OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
