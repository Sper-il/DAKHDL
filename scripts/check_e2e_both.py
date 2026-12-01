"""E2E that cho CA 2 nhanh (face + audio): train 1 epoch -> eval -> report.html.

Dung subset NHO de chay nhanh tren CPU (kiem tra logic, khong benchmark).
Chay: python scripts/check_e2e_both.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
py = sys.executable
RUN = REPO / "results" / "_e2e_both"

N_TRAIN = int(os.environ.get("N_TRAIN", "400"))
N_VAL = int(os.environ.get("N_VAL", "200"))
N_TEST = int(os.environ.get("N_TEST", "200"))

BRANCHES = [
    {
        "name": "face",
        "variant": "resnet50_gray_nopretrain",
        "train": "data/splits/face_hq_train.csv",
        "val": "data/splits/face_hq_val.csv",
        "test": "data/splits/face_hq_test.csv",
        "batch": "32",
    },
    {
        "name": "audio",
        "variant": "cnn_mel_4blocks",
        "train": "data/splits/audio_wav_hq_train.csv",
        "val": "data/splits/audio_wav_hq_val.csv",
        "test": "data/splits/audio_wav_hq_test.csv",
        "batch": "16",
    },
]

OK = True


def run(name: str, cmd: list[str], timeout: int = 2400) -> bool:
    global OK
    print(f"\n$ {name}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout,
                       env={**os.environ, "PYTHONPATH": str(REPO),
                            "PYTHONIOENCODING": "utf-8"})
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"  ✗ FAIL ({dt:.1f}s)")
        print((r.stdout or "")[-1500:])
        print((r.stderr or "")[-3000:])
        OK = False
        return False
    print(f"  ✓ OK ({dt:.1f}s)")
    for ln in (r.stdout or "").strip().split("\n")[-12:]:
        print("   ", ln)
    return True


def make_subset(src_csv: str, dst_csv: Path, n: int, seed: int = 42) -> None:
    """Lay n mau ngau nhien (stratified theo label neu duoc)."""
    df = pd.read_csv(REPO / src_csv)
    if len(df) <= n:
        df.to_csv(dst_csv, index=False)
        return
    try:
        n_lbl = df["label"].nunique()
        per = max(1, n // n_lbl)
        parts = [g.sample(min(len(g), per), random_state=seed)
                 for _, g in df.groupby("label")]
        sub = pd.concat(parts)
        if len(sub) < n:
            extra = df.drop(sub.index).sample(n - len(sub), random_state=seed)
            sub = pd.concat([sub, extra])
        sub = sub.head(n)
    except Exception:
        sub = df.sample(n, random_state=seed)
    sub.to_csv(dst_csv, index=False)


def main():
    global OK
    if RUN.exists():
        shutil.rmtree(RUN, ignore_errors=True)
    RUN.mkdir(parents=True, exist_ok=True)

    for b in BRANCHES:
        n = b["name"]
        print(f"\n{'=' * 68}\nNHÁNH {n.upper()} — variant {b['variant']}"
              f" (train={N_TRAIN} val={N_VAL} test={N_TEST})\n{'=' * 68}")

        # 0) subset nhỏ
        sub_dir = RUN / "subset"
        sub_dir.mkdir(parents=True, exist_ok=True)
        csvs = {}
        for key, src, cnt in [("train", b["train"], N_TRAIN),
                              ("val", b["val"], N_VAL),
                              ("test", b["test"], N_TEST)]:
            dst = sub_dir / f"{n}_{key}.csv"
            make_subset(src, dst, cnt)
            csvs[key] = dst.relative_to(REPO).as_posix()
            print(f"  subset {key}: {len(pd.read_csv(dst))} mẫu")

        # 1) config
        import yaml
        tc = yaml.safe_load((REPO / "configs/train_config.yaml")
                            .read_text(encoding="utf-8"))
        tc["epochs"] = 1
        tc["seed"] = 42
        tc["checkpoint_dir"] = str(REPO / "models/checkpoints")
        (REPO / "configs/train_config_e2e.yaml").write_text(
            yaml.safe_dump(tc, allow_unicode=True), encoding="utf-8")

        mc = yaml.safe_load((REPO / "configs/model_config.yaml")
                            .read_text(encoding="utf-8"))
        mc[n]["variant"] = b["variant"]
        (REPO / "configs/model_config_e2e.yaml").write_text(
            yaml.safe_dump(mc, allow_unicode=True), encoding="utf-8")

        dc = yaml.safe_load((REPO / "configs/data_config.yaml")
                            .read_text(encoding="utf-8"))
        dc[n]["batch_size"] = int(b["batch"])
        dc[n]["num_workers"] = 0
        (REPO / "configs/data_config_e2e.yaml").write_text(
            yaml.safe_dump(dc, allow_unicode=True), encoding="utf-8")

        # 2) train 1 epoch
        if not run(f"TRAIN {n}", [
                py, "-m", "src.training", "--branch", n,
                "--variant", b["variant"],
                "--config", "configs/train_config_e2e.yaml",
                "--data-config", "configs/data_config_e2e.yaml",
                "--model-config", "configs/model_config_e2e.yaml",
                "--train-csv", csvs["train"], "--val-csv", csvs["val"],
                "--epochs", "1",
                "--run-dir", str(RUN / f"train_{n}")]):
            continue

        # 3) artifact check
        td = RUN / f"train_{n}"
        for f in ["logs.txt", "metrics.json", "config.yaml",
                  "plots/loss_curve.png"]:
            e = (td / f).exists()
            print(f"    {'✓' if e else '✗'} {f}")
            OK &= e

        # 4) eval
        if not run(f"EVAL {n}", [
                py, "-m", "src.evaluation", "--branch", n,
                "--variant", b["variant"],
                "--ckpt", f"models/checkpoints/{n}/best.pt",
                "--val-csv", csvs["val"], "--test-csv", csvs["test"],
                "--run-dir", str(RUN / f"eval_{n}"),
                "--out", str(RUN / f"eval_{n}" / "metrics.json"),
                "--batch-size", b["batch"]]):
            continue

        # 5) report.html
        if not run(f"REPORT {n}", [
                py, "-m", "src.evaluation.visualize_html",
                "--run-dir", str(RUN / f"eval_{n}"),
                "--out", str(RUN / f"eval_{n}" / "report.html")]):
            continue

        rp = RUN / f"eval_{n}" / "report.html"
        if rp.exists():
            txt = rp.read_text(encoding="utf-8")
            import re
            ext = re.findall(r'(?:src|href)=[\'"]https?://[^\'"]+', txt)
            print(f"    report.html {rp.stat().st_size/1e6:.2f} MB, "
                  f"offline={'OK' if not ext else f'{len(ext)} TAI NGOAI'}")
            OK &= not ext
            for need in ["Kết quả so với target", "Ma trận nhầm lẫn",
                         "Chi tiết theo lớp", "Phân tích lỗi", "Hiệu năng"]:
                has = need in txt
                print(f"    {'✓' if has else '✗'} có mục: {need}")
                OK &= has

    print(f"\n{'=' * 68}")
    print("KẾT QUẢ:", "TẤT CẢ OK" if OK else "CÓ LỖI")
    print("=" * 68)
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
