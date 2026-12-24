"""Local search (tinh chinh) tren nen MILP: giam lech lop val/test audio.

Khoi tao tu phan cong MILP (data/splits/_milp_speakers.txt), roi thu doi
1 speaker tai 1 thoi diem. Chi cap nhat incremental nen chay nhanh.

Muc tieu: tong lech theo lop (uoc luong), kem rang buoc lech tong mau nho.
"""
import random
import time
from collections import Counter, defaultdict

import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]
N_CLS = 10

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

spks = sorted(spk_prof.keys())

# Khoi tao tu MILP
assign = {}
with open("data/splits/_milp_speakers.txt", encoding="utf-8") as f:
    for line in f:
        s, xi = line.strip().split("\t")
        assign[s] = int(xi)

# 0 = val, 1 = test
v = Counter()
t = Counter()
for s, side in assign.items():
    (t if side == 1 else v).update(spk_prof[s])

n_s = {s: sum(spk_prof[s].values()) for s in spks}


def class_diff():
    return sum(abs(v.get(i, 0) - t.get(i, 0)) for i in range(N_CLS))


def total_diff():
    return abs(sum(v.values()) - sum(t.values()))


def cost():
    return class_diff() + 0.25 * total_diff()


best_assign = dict(assign)
best_cost = cost()
best_diff = class_diff()
print(f"Khoi tao tu MILP: lech lop={best_diff}, lech tong={total_diff()}, "
      f"cost={best_cost:.2f}")

rng = random.Random(12345)
cur_cost = best_cost
t0 = time.time()
DEADLINE = time.time() + 600.0

improved = True
while improved and time.time() < DEADLINE:
    improved = False
    for s in spks:
        if time.time() > DEADLINE:
            break
        old = assign[s]
        assign[s] = 1 - old
        src = t if old == 1 else v
        dst = v if old == 1 else t
        for l, c in spk_prof[s].items():
            src[l] -= c
            dst[l] += c
        new_cost = cost()
        if new_cost < cur_cost:
            cur_cost = new_cost
            improved = True
            d = class_diff()
            if d < best_diff:
                best_diff = d
                best_assign = dict(assign)
        else:
            assign[s] = old
            for l, c in spk_prof[s].items():
                src[l] += c
                dst[l] -= c

# Giai doan: thu ngau nhien them (escape cuc bo)
if time.time() < DEADLINE:
    for it in range(200000):
        if time.time() > DEADLINE:
            break
        s = rng.choice(spks)
        old = assign[s]
        assign[s] = 1 - old
        src = t if old == 1 else v
        dst = v if old == 1 else t
        for l, c in spk_prof[s].items():
            src[l] -= c
            dst[l] += c
        new_cost = cost()
        if new_cost <= cur_cost:
            cur_cost = new_cost
            d = class_diff()
            if d < best_diff:
                best_diff = d
                best_assign = dict(assign)
        else:
            assign[s] = old
            for l, c in spk_prof[s].items():
                src[l] += c
                dst[l] -= c

print(f"Sau local search ({time.time()-t0:.1f}s): lech lop={best_diff}")

v2 = Counter()
t2 = Counter()
for s, side in best_assign.items():
    (t2 if side == 1 else v2).update(spk_prof[s])
print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
for i, lb in enumerate(LABELS):
    a, b = v2.get(i, 0), t2.get(i, 0)
    print(f"  {lb:<10}{a:>7}{b:>7}{a-b:>7}")
print(f"  {'TONG':<10}{sum(v2.values()):>7}{sum(t2.values()):>7}")

with open("data/splits/_milp_speakers.txt", "w", encoding="utf-8") as f:
    for s in spks:
        f.write(f"{s}\t{best_assign[s]}\n")
print("\nDa cap nhat data/splits/_milp_speakers.txt")
