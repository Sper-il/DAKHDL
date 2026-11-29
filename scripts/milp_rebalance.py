"""Giai MILP toi uu phan cong speaker cho val/test audio (chinh xac).

Formulation:
  x_s in {0,1}: 1 = test, 0 = val
  val_i  = total_i - sum_s c[s,i]*x_s
  test_i = sum_s c[s,i]*x_s
  d_i >= |val_i - test_i|          (bien lien tuc -> relaxation manh)
  d_T >= |val_total - test_total|

Muc tieu: min sum_i d_i + 0.25*d_T

QUAN TRONG: chi x_s la bien nguyen; d_i va d_T de lien tuc.
Dung integrality cho ca ca bien se lam yeu LP relaxation -> giai lau.
"""
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]
N_CLS = 10
TIME_LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 1800.0

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

spks = sorted(spk_prof.keys())
S = len(spks)
total = Counter(int(x) for x in allv["label"])

C = np.zeros((S, N_CLS), dtype=float)
for j, s in enumerate(spks):
    for l, c in spk_prof[s].items():
        C[j, l] = c

tot_vec = np.array([total.get(i, 0) for i in range(N_CLS)], dtype=float)
GRAND = float(tot_vec.sum())
n_s = C.sum(axis=1)

NV = S + N_CLS + 1
D_T = S + N_CLS

c_obj = np.zeros(NV)
c_obj[S:] = 1.0
c_obj[D_T] = 0.25

rows = []
lb_c = []
ub_c = []
for i in range(N_CLS):
    # val_i = tot_i - sum_s c[s,i] x_s ; test_i = sum_s c[s,i] x_s
    # val_i - test_i = tot_i - 2*sum_s c[s,i] x_s
    # d_i >= val_i - test_i  ->  tot_i - 2*sum + (-d_i) <= 0
    r = np.zeros(NV)
    r[:S] = -2.0 * C[:, i]
    r[S + i] = -1.0
    rows.append(r)
    lb_c.append(-np.inf)
    ub_c.append(-tot_vec[i])

    # d_i >= test_i - val_i -> 2*sum_s c[s,i] x_s - d_i <= tot_i
    r2 = np.zeros(NV)
    r2[:S] = 2.0 * C[:, i]
    r2[S + i] = -1.0
    rows.append(r2)
    lb_c.append(-np.inf)
    ub_c.append(tot_vec[i])

# Tong mau: |val_total - test_total| = |GRAND - 2*sum_s n_s x_s|
r = np.zeros(NV)
r[:S] = -2.0 * n_s
r[D_T] = -1.0
rows.append(r)
lb_c.append(-np.inf)
ub_c.append(-GRAND)

r2 = np.zeros(NV)
r2[:S] = 2.0 * n_s
r2[D_T] = -1.0
rows.append(r2)
lb_c.append(-np.inf)
ub_c.append(GRAND)

A = np.array(rows)
constraints = LinearConstraint(A, lb=np.array(lb_c), ub=np.array(ub_c))

# CHI x_s la bien nguyen; d_i, d_T lien tuc
integrality = np.zeros(NV)
integrality[:S] = 1

lb = np.zeros(NV)
ubv = np.ones(NV)
ubv[S:] = float(tot_vec.max())
bounds = Bounds(lb=lb, ub=ubv)

t0 = time.time()
res = milp(c=c_obj, constraints=constraints, integrality=integrality,
           bounds=bounds,
           options={"time_limit": TIME_LIMIT, "mip_rel_gap": 0.0,
                    "presolve": True})
print(f"MILP xong sau {time.time()-t0:.1f}s, status={res.status} ({res.message})")
if res.x is None:
    sys.exit(1)

x = np.round(res.x[:S]).astype(int)
val = tot_vec - C.T @ x
test = C.T @ x
print(f"\nTong lech lop = {int(np.abs(val-test).sum())} | "
      f"lech tong mau = {int(abs(val.sum()-test.sum()))}")
print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
for i, lb_ in enumerate(LABELS):
    print(f"  {lb_:<10}{int(val[i]):>7}{int(test[i]):>7}{int(val[i]-test[i]):>7}")
print(f"  {'TONG':<10}{int(val.sum()):>7}{int(test.sum()):>7}")

with open("data/splits/_milp_speakers.txt", "w", encoding="utf-8") as f:
    for s, xi in zip(spks, x):
        f.write(f"{s}\t{xi}\n")
print("\nDa luu data/splits/_milp_speakers.txt")
