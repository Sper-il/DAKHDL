"""Phan tich gioi han cua rang buoc speaker cho phan bo lop val/test audio."""
import pandas as pd
from collections import Counter

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

print(f"Tong mau val+test = {len(allv)}, so speaker = "
      f"{allv['speaker'].nunique()}")

# Ho so nhan cua tung speaker
prof = {}
for spk, lb in zip(allv["speaker"].astype(str), allv["label"]):
    prof.setdefault(spk, Counter())[int(lb)] += 1

print("\n=== Tong mau theo lop (val+test) ===")
tot = Counter(int(x) for x in allv["label"])
for i, lb in enumerate(LABELS):
    n = tot.get(i, 0)
    parity = "CHAN (chia duoc bang nhau)" if n % 2 == 0 else "LE (lech toi da 1)"
    print(f"  {lb:<10} {n:>6}  {parity}")

print("\n=== Speaker nao chiu mau cho lop nao (chi lop < 300 mau) ===")
for i, lb in enumerate(LABELS):
    if tot.get(i, 0) >= 300:
        continue
    holders = [(s, prof[s][i]) for s in prof if prof[s][i] > 0]
    holders.sort(key=lambda x: -x[1])
    detail = ", ".join(f"{s}:{c}" for s, c in holders[:12])
    print(f"  {lb:<10} tong={tot.get(i,0):<5} so_speaker={len(holders)}  {detail}")

print("\n=== Speaker da nam trong ca val va test (bi tach) ===")
sa = set(va["speaker"].astype(str))
sb = set(te["speaker"].astype(str))
print(f"  speaker chi o val: {len(sa - sb)}, chi o test: {len(sb - sa)}, "
      f"ca hai: {len(sa & sb)}")

print("\n=== Speaker trong TRAIN co bi lo trong val/test? ===")
tr = pd.read_csv("data/splits/audio_wav_hq_train.csv")
st = set(tr["speaker"].astype(str))
print(f"  train speakers={len(st)} | giao train&val={len(st & sa)} | "
      f"giao train&test={len(st & sb)}")
