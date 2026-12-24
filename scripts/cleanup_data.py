"""Don data/ theo pham vi an toan (xoa ~40 GB) va to chuc lai bo du lieu.

XOA:
  1. 3 file zip trung lap voi thu muc da giai nen (MEAD_corpus/features/test_wavs)
  2. MEAD_corpus/MEAD_processed/*.pt (spec spectrogram, 11.5 GB) - khong script nao dung
  3. data/processed/audio_10k/*.npy (mel cu 6.6 GB) - da thay bang bo WAV
  4. manifest mel cu khong con dung: audio_10k_*.csv, audio_hq_*.csv, audio_*_proc.csv

GIU:
  - data/processed/face_10k/ + face_hq_*.csv (bo 10k la noi dung)
  - data/processed/audio_wav_10k/ + audio_wav_hq_*.csv (backend chinh)
  - data/raw/** (nguon goc: FER2013 cache, crema, asvp, extra)
  - data/MEAD/**, data/MEAD_corpus/**, data/MEAD_processed/**
  - data/.cache/kagglehub/**/fer2013 (nguon FER2013 duy nhat)

Chay: python scripts/cleanup_data.py [--dry-run]
"""
from __future__ import annotations
import argparse
import os
import shutil
from pathlib import Path

def dir_size(p: Path) -> tuple[int, int]:
    total = 0
    n = 0
    stack = [p]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                            n += 1
                    except OSError:
                        pass
        except OSError:
            pass
    return total, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    targets: list[tuple[str, Path]] = [
        ("zip trung lap (da giai nen)", Path("data/MEAD_corpus.zip")),
        ("zip trung lap (da giai nen)", Path("data/MEAD_features.zip")),
        ("zip trung lap (da giai nen)", Path("data/MEAD_test_wavs.zip")),
        ("mel .npy cu (thay bang WAV)", Path("data/processed/audio_10k")),
    ]
    for f in ["audio_10k_train.csv", "audio_10k_val.csv", "audio_10k_test.csv",
              "audio_hq_train.csv", "audio_hq_val.csv", "audio_hq_test.csv",
              "audio_train_proc.csv", "audio_val_proc.csv", "audio_test_proc.csv"]:
        targets.append(("manifest mel cu", Path("data/splits") / f))

    # file .pt trong MEAD_corpus
    pt_dir = Path("data/MEAD_corpus/MEAD_processed")
    pt_files = sorted(pt_dir.glob("*.pt")) if pt_dir.exists() else []

    total = 0
    print("=== KEPT / XOA ===")
    for desc, p in targets:
        if not p.exists():
            print(f"  [skip] {p} - khong ton tai")
            continue
        if p.is_dir():
            sz, n = dir_size(p)
        else:
            sz, n = p.stat().st_size, 1
        total += sz
        print(f"  [XOA ] {desc:32s} {p}  {sz/1e9:7.3f} GB  {n} items")
    if pt_files:
        sz = sum(f.stat().st_size for f in pt_files)
        total += sz
        print(f"  [XOA ] {'spec .pt (khong dung)':32s} {pt_dir}/*.pt  {sz/1e9:7.3f} GB  {len(pt_files)} files")

    print(f"\nTong se giai phong: {total/1e9:.2f} GB")

    if args.dry_run:
        print("\n--dry-run: KHONG xoa gi.")
        return

    for desc, p in targets:
        if not p.exists():
            continue
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            print(f"  da xoa: {p}")
        except Exception as e:
            print(f"  LOI xoa {p}: {e}")

    if pt_files:
        for f in pt_files:
            try:
                f.unlink()
            except OSError:
                pass
        print(f"  da xoa {len(pt_files)} file .pt")

    # don thu muc rong
    for d in [Path("data/processed"), Path("data/splits")]:
        if d.exists():
            for sub in d.iterdir():
                if sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()
                    print(f"  da xoa thu muc rong: {sub}")

    print(f"\nHOAN TAT. Giai phong ~{total/1e9:.2f} GB.")

if __name__ == "__main__":
    main()
