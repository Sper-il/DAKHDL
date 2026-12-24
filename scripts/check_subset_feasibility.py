"""Kiem tra lech toi thieu THAT SU kha thi cho tung lop voi rang buoc speaker.

Moi lop i: val_i = tong mau cua cac speaker gan 0.
De val_i == test_i can subset cua speaker co tong mau lop i = total_i/2.

Bien 'counts' la so mau lop i cua TUNG speaker (chi nhung speaker co mau lop i).
Dung bitset de kiem tra subset-sum.
"""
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


def reachable(counts):
    bits = 1
    for c in counts:
        bits |= bits << c
    return bits


def closest_subset(counts, target):
    """Tim tong subset gan target nhat (subset-sum bang bitset + truy nguoc)."""
    bits = reachable(counts)
    for d in range(0, target + 1):
        if ((bits >> (target - d)) & 1):
            return target - d
        if ((bits >> (target + d)) & 1):
            return target + d
    return None


print("=== Lech toi thieu theo tung lop (bo qua rang buoc dong thai) ===")
print(f"{'lop':<11}{'tong':>7}{'nspeaker':>10}{'target':>8}{'lech_min':>10}"
      f"{'dat_duoc':>10}")
min_sum = 0
for i, lb in enumerate(LABELS):
    counts = [spk_prof[s].get(i, 0) for s in spk_prof]
    counts = [c for c in counts if c > 0]
    n = tot.get(i, 0)
    target = n // 2
    c = closest_subset(counts, target)
    diff = abs(c - target) if c is not None else n
    # lech val/test = 2 * diff
    min_sum += diff
    parity = "le" if n % 2 else "chan"
    print(f"{lb:<11}{n:>7}{len(counts):>10}{target:>8}{2*diff:>10}"
          f"{'x' if 2*diff<=1 else '':>10}  ({parity})")

print(f"\n  => Lech tong toi thieu (ly thuyet, bo qua rang buoc dong thai) = "
      f"{2*min_sum} mau")

print("\n=== Lop co rang buoc manh (khong the lech 0/1) ===")
for i, lb in enumerate(LABELS):
    counts = [spk_prof[s].get(i, 0) for s in spk_prof]
    counts = [c for c in counts if c > 0]
    n = tot.get(i, 0)
    target = n // 2
    c = closest_subset(counts, target)
    diff = abs(c - target)
    if diff > 1:
        vals = sorted(counts, reverse=True)
        print(f"  {lb:<11} tong={n} target={target} -> subset gan nhat={c} "
              f"(lech {diff})")
        print(f"              so mau/speaker (top 12): {vals[:12]}")
        print(f"              so mau/speaker (bot 12): {vals[-12:]}")
