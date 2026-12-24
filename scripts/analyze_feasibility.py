"""Tim phan cong speaker toi uu: lech lop val/test audio nho nhat.

Toi uu incremental (chi cap nhat 1 speaker moi vong) nen chay nhanh.
"""
import random
import time
import pandas as pd
from collections import Counter, defaultdict

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

va = pd.read_csv("data/splits/audio_wav_hq_val.csv")
te = pd.read_csv("data/splits/audio_wav_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)

spk_prof = defaultdict(Counter)
for s, l in zip(allv["speaker"].astype(str), allv["label"].astype(int)):
    spk_prof[s][l] += 1

spks = list(spk_prof.keys())
N_CLS = 10


def imbalance(c):
    vals = [c.get(i, 0) for i in range(N_CLS)]
    return max(vals) / max(1, min(vals))


def run_sa(seed, n_iter):
    r = random.Random(seed)
    assign = {s: r.randint(0, 1) for s in spks}
    v = Counter()
    t = Counter()
    for s, side in assign.items():
        (v if side == 0 else t).update(spk_prof[s])

    def diff():
        return sum(abs(v.get(i, 0) - t.get(i, 0)) for i in range(N_CLS))

    def full_cost():
        return diff() + 0.5 * (imbalance(v) + imbalance(t))

    cur = full_cost()
    best_assign, best_cost = dict(assign), cur
    best_diff = diff()
    for it in range(n_iter):
        s = r.choice(spks)
        old = assign[s]
        # chuyen sang split kia
        assign[s] = 1 - old
        dst = t if old == 0 else v
        src = v if old == 0 else t
        for l, c in spk_prof[s].items():
            dst[l] += c
            src[l] -= c
        new = full_cost()
        temp = max(0.05, 3.0 * (1 - it / n_iter))
        if new < cur or r.random() < pow(2.718281828, -(new - cur) / temp):
            cur = new
            d = diff()
            if d < best_diff:
                best_diff = d
                best_assign = dict(assign)
        else:
            assign[s] = old
            dst = src
            for l, c in spk_prof[s].items():
                dst[l] += c
                src[l] -= c
    return best_assign, best_diff


if __name__ == "__main__":
    t0 = time.time()
    best = None
    for seed in range(60):
        a, d = run_sa(seed, 40000)
        if best is None or d < best[0]:
            best = (d, a, seed)
    print(f"tot lech toi uu = {best[0]} mau (seed={best[2]}, "
          f"{time.time()-t0:.1f}s)")

    assign = best[1]
    v, t = Counter(), Counter()
    for s, side in assign.items():
        (v if side == 0 else t).update(spk_prof[s])
    print(f"  {'lop':<10}{'val':>7}{'test':>7}{'lech':>7}")
    for i, lb in enumerate(LABELS):
        a, b = v.get(i, 0), t.get(i, 0)
        print(f"  {lb:<10}{a:>7}{b:>7}{a-b:>7}")
    print(f"  {'TONG':<10}{sum(v.values()):>7}{sum(t.values()):>7}")
    print(f"  max/min val={max(v.values())/max(1,min(v.values())):.2f}x "
          f"test={max(t.values())/max(1,min(t.values())):.2f}x")
