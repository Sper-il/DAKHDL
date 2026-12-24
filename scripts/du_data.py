"""Đo nhanh dung lượng từng thư mục con trong data/ (scandir 1 cap)."""
import os
from pathlib import Path

def size_of(p: Path):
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

root = Path("data")
print(f"{'path':42s} {'GB':>9s} {'files':>9s}")
rows = []
for p in sorted(root.iterdir()):
    if p.is_dir():
        t, n = size_of(p)
    else:
        t, n = p.stat().st_size, 1
    rows.append((str(p), t / 1e9, n))
    print(f"{str(p):42s} {t/1e9:9.3f} {n:9d}")

print("\n=== chi tiet data/processed ===")
proc = Path("data/processed")
if proc.exists():
    for p in sorted(proc.iterdir()):
        t, n = size_of(p) if p.is_dir() else (p.stat().st_size, 1)
        print(f"{str(p):42s} {t/1e9:9.3f} {n:9d}")

print("\n=== chi tiet data/raw ===")
raw = Path("data/raw")
if raw.exists():
    for p in sorted(raw.iterdir()):
        t, n = size_of(p) if p.is_dir() else (p.stat().st_size, 1)
        print(f"{str(p):42s} {t/1e9:9.3f} {n:9d}")

print("\n=== data/MEAD* ===")
for p in sorted(root.glob("MEAD*")):
    t, n = size_of(p) if p.is_dir() else (p.stat().st_size, 1)
    print(f"{str(p):42s} {t/1e9:9.3f} {n:9d}")

print("\n=== .cache ===")
for p in sorted(root.glob(".cache")):
    t, n = size_of(p) if p.is_dir() else (p.stat().st_size, 1)
    print(f"{str(p):42s} {t/1e9:9.3f} {n:9d}")
