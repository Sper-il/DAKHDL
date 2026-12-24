"""Áp dụng phân công speaker tối ưu vào split val/test audio.

Input : data/splits/_milp_speakers.txt  (speaker \t 0=val, 1=test)
Output: cap nhat data/splits/audio_wav_hq_val.csv va _test.csv

Khong sua split train. Giu nguyen thu tu cot va tat ca mau.
"""
import sys
from collections import Counter

import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/splits/_milp_speakers.txt"
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

assign = {}
with open(SRC, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        s, xi = line.split("\t")
        assign[s] = int(xi)

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

# Kiem tra day du speaker
missing = set(allv["speaker"].astype(str)) - set(assign)
if missing:
    print(f"THIEU {len(missing)} speaker trong {SRC}: {list(missing)[:5]}")
    sys.exit(1)

side = allv["speaker"].astype(str).map(assign)
new_va = allv[side == 0].reset_index(drop=True)
new_te = allv[side == 1].reset_index(drop=True)

cv = Counter(new_va["label"].astype(int).tolist())
ct = Counter(new_te["label"].astype(int).tolist())
diff = sum(abs(cv.get(i, 0) - ct.get(i, 0)) for i in range(10))

print(f"val={len(new_va)} test={len(new_te)} | tong lech lop = {diff}")
print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
for i, lb in enumerate(LABELS):
    a, b = cv.get(i, 0), ct.get(i, 0)
    print(f"  {lb:<10}{a:>7}{b:>7}{a-b:>7}")

# Kiem tra khong co speaker nao o ca hai split
sv = set(new_va["speaker"].astype(str))
st = set(new_te["speaker"].astype(str))
print(f"\nspeaker chi val={len(sv-st)}, chi test={len(st-sv)}, "
      f"ca hai={len(sv & st)}")

# Kiem tra khong loai vong train
tr = pd.read_csv("data/splits/audio_wav_hq_train.csv")
str_ = set(tr["speaker"].astype(str))
print(f"giao train&val={len(str_ & sv)}, train&test={len(str_ & st)}")

if len(sv & st) or (str_ & sv) or (str_ & st):
    print("LOI: vi pham rang buoc leakage. Khong ghi file.")
    sys.exit(1)

new_va.to_csv("data/splits/audio_wav_hq_val.csv", index=False)
new_te.to_csv("data/splits/audio_wav_hq_test.csv", index=False)
print("\nDa ghi data/splits/audio_wav_hq_val.csv va _test.csv")
