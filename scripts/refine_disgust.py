"""Tinh chinh cuoi: co dinh lop 'disgust' o lech toi thieu, toi uu 9 lop con lai.

Buoc 1: xac dinh cac tap subset speaker cho disgust co tong mau gan nua/2 nhat.
Buoc 2: voi moi tap, gan cac speaker do vao val, phan bo 9 lop con lai bang
        simulated annealing (chi doi 1 speaker khong thuoc tap co dinh).
Buoc 3: chon ket qua tot nhat.
"""
import random
import time
from collections import Counter, defaultdict

import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]
N_CLS = 10
DISGUST = 1

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

spks = sorted(spk_prof.keys())
tot = Counter(int(x) for x in allv["label"])

# --- Buoc 1: tim tap subset cho disgust ---
d_counts = {s: spk_prof[s].get(DISGUST, 0) for s in spks
            if spk_prof[s].get(DISGUST, 0) > 0}
tot_d = tot[DISGUST]
target_d = tot_d // 2
vals = list(d_counts.values())
spk_d = list(d_counts.keys())
print(f"disgust: tong={tot_d}, target={target_d}, n_speaker={len(vals)}")

best_subsets = []
n_d = len(vals)


def rec(i, cur, acc):
    if len(best_subsets) > 4000:
        return
    if i == n_d:
        s = sum(cur)
        if abs(s - target_d) <= 7:
            best_subsets.append((abs(s - target_d), s, tuple(acc)))
        return
    if sum(cur) + sum(vals[i:]) < target_d - 7:
        return
    acc.append(i)
    rec(i + 1, cur + [vals[i]], acc)
    acc.pop()
    rec(i + 1, cur, acc)


rec(0, [], [])
best_subsets.sort(key=lambda x: (x[0], abs(x[1] - target_d)))
print(f"  tim duoc {len(best_subsets)} tap subset, 5 tot nhat:")
for d, s, idxs in best_subsets[:5]:
    print(f"    lech={d} tong={s} so_speaker={len(idxs)}")

# Lay cac tap tot nhat (lech = 13) -> dung lam co dinh
top = [b for b in best_subsets if b[0] == best_subsets[0][0]][:60]
print(f"  dung {len(top)} tot nhat de toi uu 9 lop con lai")


def imbalance(c):
    v = [c.get(i, 0) for i in range(N_CLS)]
    return max(v) / max(1, min(v))


def evaluate(assign):
    v, t = Counter(), Counter()
    for s, side in assign.items():
        (t if side == 1 else v).update(spk_prof[s])
    diff = sum(abs(v.get(i, 0) - t.get(i, 0)) for i in range(N_CLS))
    return diff, imbalance(v) + imbalance(t), v, t


best_overall = None
t0 = time.time()
for subset in top:
    fixed_val = {spk_d[i] for i in subset[2]}
    free = [s for s in spks if s not in fixed_val]
    for seed in range(3):
        r = random.Random(seed)
        assign = {s: (0 if s in fixed_val else r.randint(0, 1)) for s in spks}
        v = Counter()
        t = Counter()
        for s, side in assign.items():
            (t if side == 1 else v).update(spk_prof[s])

        def cls_diff():
            return sum(abs(v.get(i, 0) - t.get(i, 0)) for i in range(N_CLS))

        def cost():
            return cls_diff() + 0.3 * abs(sum(v.values()) - sum(t.values())) \
                + 0.2 * (imbalance(v) + imbalance(t))

        cur = cost()
        bb, bc = dict(assign), cur
        bd = cls_diff()
        for it in range(30000):
            s = r.choice(free)
            old = assign[s]
            assign[s] = 1 - old
            src = t if old == 1 else v
            dst = v if old == 1 else t
            for l, c in spk_prof[s].items():
                src[l] -= c
                dst[l] += c
            new = cost()
            temp = max(0.05, 3.0 * (1 - it / 30000))
            if new < cur or r.random() < pow(2.718281828, -(new - cur) / temp):
                cur = new
                d = cls_diff()
                if d < bd:
                    bd = d
                    bb = dict(assign)
            else:
                assign[s] = old
                for l, c in spk_prof[s].items():
                    src[l] += c
                    dst[l] -= c
        if best_overall is None or bd < best_overall[0]:
            best_overall = (bd, dict(bb))
    if time.time() - t0 > 900:
        break

print(f"\nKet qua tot nhat: lech lop = {best_overall[0]} "
      f"({time.time()-t0:.1f}s)")

assign = best_overall[1]
v, t = Counter(), Counter()
for s, side in assign.items():
    (t if side == 1 else v).update(spk_prof[s])
print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
for i, lb in enumerate(LABELS):
    a, b = v.get(i, 0), t.get(i, 0)
    print(f"  {lb:<10}{a:>7}{b:>7}{a-b:>7}")
print(f"  {'TONG':<10}{sum(v.values()):>7}{sum(t.values()):>7}")

with open("data/splits/_milp_speakers.txt", "w", encoding="utf-8") as f:
    for s in spks:
        f.write(f"{s}\t{assign[s]}\n")
print("\nDa luu data/splits/_milp_speakers.txt")
