"""Kiem tra tai nguyen cho cac lop thieu mau: con du lieu chua dung het?"""
from collections import Counter

import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

print("=== 1. TAI NGUON TRONG BO HQ (chi real) ===")
for mod, pre in [("face", "face_hq"), ("audio", "audio_wav_hq")]:
    print(f"\n--- {mod} ---")
    allv = pd.concat([pd.read_csv(f"data/splits/{pre}_{s}.csv")
                      for s in ["train", "val", "test"]], ignore_index=True)
    real = allv[~allv["source"].astype(str).str.contains("+aug", regex=False)
                & ~allv["quality"].astype(str).str.contains("aug")]
    src = real.groupby("label")["source"].agg(lambda x: sorted(set(x)))
    cnt = Counter(real["label"].astype(int).tolist())
    for i, lb in enumerate(LABELS):
        n = cnt.get(i, 0)
        ss = src.get(i, [])
        ss = ss[:4] + ([f"...+{len(ss)-4}"] if len(ss) > 4 else [])
        print(f"  {lb:<10} real={n:>6}  nguon={ss}")

print("\n\n=== 2. TAI NGUON GOC TRONG data/raw (chua dung het?) ===")
import os

for root, dirs, files in os.walk("data/raw"):
    depth = root.count(os.sep) - "data/raw".count(os.sep)
    if depth > 3:
        dirs[:] = []
        continue
    wav = [f for f in files if f.lower().endswith(".wav")]
    png = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    csv = [f for f in files if f.lower().endswith(".csv")]
    if wav or png or csv:
        print(f"  {root:<55} wav={len(wav):>6} img={len(png):>6} csv={len(csv)}")
