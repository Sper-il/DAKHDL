"""Tai FER2013 (nhanh mat 7 lop goc) vao data/raw/fer2013.csv.

Thu theo thu tu:
  1. Kaggle msambare/fer2013 (co fer2013.csv san)
  2. Kaggle arashnic/fer2013 (du phong)
  3. HuggingFace: neu kaggle that bai, in huong dan thu cong.
Cache kagglehub chuyen sang E de do day o C.
Chay: python -m src.data.download_fer
"""
from __future__ import annotations
import os, shutil
from pathlib import Path

OUT = Path("data/raw/fer2013.csv")
CACHE = Path("E:/DAKHDL/data/.cache/kagglehub")
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KAGGLEHUB_CACHE", str(CACHE))

CANDIDATES = ["msambare/fer2013", "arashnic/fer2013", "deadskull7/fer2013-in-csv"]

def main():
    if OUT.exists() and OUT.stat().st_size > 1_000_000:
        print(f"[fer] da co {OUT} ({OUT.stat().st_size} bytes)")
        return
    try:
        import kagglehub
    except ImportError:
        print("[fer] thieu kagglehub: pip install kagglehub")
        raise SystemExit(1)
    for repo in CANDIDATES:
        try:
            print(f"[fer] thu {repo} ...")
            src = Path(kagglehub.dataset_download(repo))
            print(f"[fer] cache: {src}")
            # tim file csv chua pixels
            cands = list(src.rglob("fer2013.csv")) + list(src.rglob("*.csv"))
            best = None
            for c in cands:
                try:
                    if c.stat().st_size > 1_000_000:
                        # kiem tra nhanh co cot pixels
                        with open(c, encoding="utf-8", errors="ignore") as f:
                            head = f.readline()
                        if "pixel" in head.lower():
                            best = c
                            break
                except Exception:
                    continue
            if best is None:
                print(f"[fer] {repo}: khong thay csv pixels")
                continue
            OUT.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, OUT)
            print(f"[fer] xong: {best.name} ({OUT.stat().st_size} bytes) -> {OUT}")
            return
        except Exception as e:
            print(f"[fer] {repo} loi: {e}")
            continue
    print("[fer] HUONG DAN THU CONG:")
    print("  1. Vao https://www.kaggle.com/datasets/msambare/fer2013 tai fer2013.csv")
    print("  2. Chep vao data/raw/fer2013.csv (cot emotion,pixels[,Usage])")
    raise SystemExit(1)

if __name__ == "__main__":
    main()
