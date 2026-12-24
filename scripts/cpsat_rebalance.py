"""CP-SAT co hint tu nghiem MILP, toi uu lech lop val/test audio.

Buoc 1: doc nghiem MILP tu data/splits/_milp_speakers.txt lam hint.
Buoc 2: them rang buoc lech tong mau nho (|val_total - test_total| <= 15).
Buoc 3: giai CP-SAT de tim phan con tot hon.

Tieu chi: tong lech lop (uoc luong) + 0.25 * lech tong mau.
"""
import sys
import time
from collections import Counter, defaultdict

import pandas as pd
from ortools.sat.python import cp_model

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]
N_CLS = 10
TIME_LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0
MAX_TOTAL_DIFF = int(sys.argv[2]) if len(sys.argv) > 2 else 15

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

spks = sorted(spk_prof.keys())
S = len(spks)
total = Counter(int(x) for x in allv["label"])

# Hint tu MILP
hint = {}
try:
    with open("data/splits/_milp_speakers.txt", encoding="utf-8") as f:
        for line in f:
            s, xi = line.strip().split("\t")
            hint[s] = int(xi)
    print(f"Da doc hint tu MILP: {len(hint)} speaker")
except FileNotFoundError:
    print("Khong co hint MILP")

model = cp_model.CpModel()
x = [model.NewBoolVar(f"x_{j}") for j in range(S)]
d = [model.NewIntVar(0, 100000, f"d_{i}") for i in range(N_CLS)]
d_tot = model.NewIntVar(0, MAX_TOTAL_DIFF, "d_tot")

for i in range(N_CLS):
    tot_i = total.get(i, 0)
    expr = tot_i - 2 * sum(spk_prof[s].get(i, 0) * x[j]
                           for j, s in enumerate(spks))
    model.AddAbsEquality(d[i], expr)

n_s = [sum(spk_prof[s].values()) for s in spks]
grand = sum(n_s)
model.AddAbsEquality(d_tot, grand - 2 * sum(n_s[j] * x[j] for j in range(S)))
model.Add(d_tot <= MAX_TOTAL_DIFF)

model.Minimize(sum(d) + 0.25 * d_tot)

# Them hint
for j, s in enumerate(spks):
    if s in hint:
        model.AddHint(x[j], hint[s])

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = TIME_LIMIT
solver.parameters.num_search_workers = 8

t0 = time.time()
status = solver.Solve(model)
print(f"CP-SAT xong sau {time.time()-t0:.1f}s, status={solver.StatusName(status)}")

val = Counter()
test = Counter()
for j, s in enumerate(spks):
    side = solver.Value(x[j])
    (test if side == 1 else val).update(spk_prof[s])

diff = sum(abs(val.get(i, 0) - test.get(i, 0)) for i in range(N_CLS))
tdiff = abs(sum(val.values()) - sum(test.values()))
print(f"\nTong lech lop = {diff} | lech tong mau = {tdiff}")
print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
for i, lb in enumerate(LABELS):
    a, b = val.get(i, 0), test.get(i, 0)
    print(f"  {lb:<10}{a:>7}{b:>7}{a-b:>7}")
print(f"  {'TONG':<10}{sum(val.values()):>7}{sum(test.values()):>7}")

# So sanh voi hint
if hint:
    hv, ht = Counter(), Counter()
    for s, side in hint.items():
        (ht if side == 1 else hv).update(spk_prof[s])
    hdiff = sum(abs(hv.get(i, 0) - ht.get(i, 0)) for i in range(N_CLS))
    print(f"\n  (hint MILP: lech lop={hdiff})")

with open("data/splits/_cpsat_speakers.txt", "w", encoding="utf-8") as f:
    for j, s in enumerate(spks):
        f.write(f"{s}\t{solver.Value(x[j])}\n")
print("\nDa luu data/splits/_cpsat_speakers.txt")
