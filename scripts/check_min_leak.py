"""Phan tich chi tiet gioi han cua lop disgust + lech ly thuyet toi thieu tong."""
from collections import Counter, defaultdict

import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

tot = Counter(int(x) for x in allv["label"])

print("=== PHOI TOI THIEU LY THUYET ===")
print("Lop nao tong CHAN: co the lech 0. Lop tong LE: lech >= 1.\n")
print(f"{'lop':<11}{'tong':>7}{'ns pk':>7}{'target':>8}{'d_le':>6}{'min_lech':>10}")
total_min = 0
for i, lb in enumerate(LABELS):
    counts = [spk_prof[s].get(i, 0) for s in spk_prof]
    counts = [c for c in counts if c > 0]
    n = tot.get(i, 0)
    bits = 1
    for c in counts:
        bits |= bits << c
    target = n // 2
    # tim tong gan target nhat
    best = None
    for d in range(0, target + 2):
        if ((bits >> (target - d)) & 1):
            best = target - d
            break
        if ((bits >> (target + d)) & 1):
            best = target + d
            break
    diff = abs(best - target) if best is not None else n
    parity_min = n % 2  # lech phai cung par voi tong
    leak = max(2 * diff, parity_min)
    if 2 * diff % 2 != parity_min:
        leak = 2 * diff + 1
    total_min += leak
    print(f"{lb:<11}{n:>7}{len(counts):>7}{target:>8}{parity_min:>6}{leak:>10}")

print(f"\n  => TONG LECH TOI THIEU LY THUYET = {total_min} mau")
print(f"     (MILP hien tai dat 21, CP-SAT dat 25)")

print("\n=== VI DU LOP DISGUST ===")
i = 6
counts = [spk_prof[s].get(i, 0) for s in spk_prof]
counts = [c for c in counts if c > 0]
n = tot[i]
print(f"  tong mau = {n}, so mau/speaker = {sorted(counts, reverse=True)}")
print(f"  -> chi co {sorted(set(counts))} mau/speaker")
print(f"  -> moi subset co tong = 14a + 13b (a<=24, b<=1)")
print(f"  -> target = {n//2}: 14*12=168 (lech 13), 14*12+13=181 (lech 13)")
print(f"  => val/test cho disgust phai lech >= 13 mau, KHONG THE bang duoc.")
