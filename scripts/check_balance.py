"""Bieu do so luong mau theo lop: co bang nhau khong?"""
from collections import Counter

import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

SETS = [
    ("MAT train", "data/splits/face_hq_train.csv"),
    ("MAT val", "data/splits/face_hq_val.csv"),
    ("MAT test", "data/splits/face_hq_test.csv"),
    ("TIENG train", "data/splits/audio_wav_hq_train.csv"),
    ("TIENG val", "data/splits/audio_wav_hq_val.csv"),
    ("TIENG test", "data/splits/audio_wav_hq_test.csv"),
]

for name, path in SETS:
    d = pd.read_csv(path)
    c = Counter(d["label"].astype(int).tolist())
    vals = [c.get(i, 0) for i in range(10)]
    mn, mx = min(vals), max(vals)
    equal = "BANG NHAU" if mn == mx else "KHAC"
    print(f"\n=== {name} (n={len(d)}) -> {equal} ===")
    print(f"  {'lop':<12}{'so mau':>9}{'%':>8}")
    for i, lb in enumerate(LABELS):
        v = c.get(i, 0)
        print(f"  {lb:<12}{v:>9}{100*v/len(d):>7.1f}%")
    print(f"  {'---':<12}{'':>9}")
    print(f"  {'min/max':<12}{mn:>4} / {mx:<4}  ty le {mx/max(1,mn):.2f}x"
          f"{'  (bang nhau)' if mn == mx else ''}")

print("\n" + "=" * 60)
print("TOM TAT")
print("=" * 60)
for name, path in SETS:
    d = pd.read_csv(path)
    c = Counter(d["label"].astype(int).tolist())
    vals = [c.get(i, 0) for i in range(10)]
    mn, mx = min(vals), max(vals)
    print(f"{name:<14} n={len(d):>6}  min={mn:>5} max={mx:>5}  "
          f"{'BANG NHAU' if mn == mx else f'{mx/max(1,mn):.2f}x'}")
