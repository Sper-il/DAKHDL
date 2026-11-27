"""Can bang lai val/test: hai split co CUNG phan bo lop, van khong ro ri speaker.

Ly do can:
- Bo HQ goc chia val+test theo 70/15/15 nen val/test lech phan bo lop
  (tieng lech 242 mau o 'surprise', mat lech o 'sad'/'surprise').
- Val/test lech nhau lam so accuracy/F1 giua 2 tap khong so sanh duoc.

Cach lam:
- Chi xai nguon REAL (bo het ban '+aug').
- Gop val + test hien tai, chia lai bang bo toi uu phan cong speaker:
  moi speaker duoc gan nguyen vao 1 split (khong tach speaker -> khong ro ri),
  toi uu de 2 split co phan bo lop gan bang nhau.
- KHONG doi split train.

Chay: python -m src.data.rebalance_eval_splits [--dry-run]
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
          "contempt", "boredom", "excited"]
N_CLS = 10


def is_real(df: pd.DataFrame) -> pd.DataFrame:
    """Chi giu ban that: quality bat dau bang 'real' va source khong co '+aug'."""
    if "quality" in df.columns:
        mask = df["quality"].astype(str).str.startswith("real")
    else:
        mask = pd.Series(True, index=df.index)
    if "source" in df.columns:
        mask &= ~df["source"].astype(str).str.contains("+aug", regex=False)
    return df[mask].copy()


def imbalance(c: Counter) -> float:
    vals = [c.get(i, 0) for i in range(N_CLS)]
    return max(vals) / max(1, min(vals))


def optimize_speakers(speaker_counts: dict[str, Counter],
                      total: Counter,
                      n_iter: int = 40000,
                      seed: int = 42) -> dict[str, int]:
    """Phan cong speaker vao val/test (0/1) toi uu do lech lop nho nhat.

    Dung simulated annealing: khoi tao ngau nhien, thu doi 1 speaker,
    chap nhan neu tong do lech giam (hoac xac suat de tho ra cuc bo).
    """
    rng = random.Random(seed)
    spks = list(speaker_counts.keys())
    assign = {s: rng.randint(0, 1) for s in spks}

    def counts_of(a: dict[str, int]) -> tuple[Counter, Counter]:
        v, t = Counter(), Counter()
        for s, side in a.items():
            (v if side == 0 else t).update(speaker_counts[s])
        return v, t

    def cost(a: dict[str, int]) -> float:
        v, t = counts_of(a)
        diff = sum(abs(v.get(i, 0) - t.get(i, 0)) for i in range(N_CLS))
        # uu tien tong lech nho, sau do can bang trong tung split
        imb = imbalance(v) + imbalance(t)
        return diff + 0.5 * imb

    cur = cost(assign)
    best, best_cost = dict(assign), cur
    for it in range(n_iter):
        s = rng.choice(spks)
        old = assign[s]
        assign[s] = 1 - old
        new = cost(assign)
        temp = max(0.05, 3.0 * (1 - it / n_iter))
        if new < cur or rng.random() < pow(2.718281828, -(new - cur) / temp):
            cur = new
            if new < best_cost:
                best, best_cost = dict(assign), new
        else:
            assign[s] = old
    return best


def split_frame(df: pd.DataFrame, assign: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    side = df["speaker"].astype(str).map(assign)
    a = df[side == 0].reset_index(drop=True)
    b = df[side == 1].reset_index(drop=True)
    return a, b


def report(name: str, a: pd.DataFrame, b: pd.DataFrame, extra: str = "") -> None:
    ca, cb = Counter(a["label"].tolist()), Counter(b["label"].tolist())
    print(f"\n== {name} ==")
    print(f"  val={len(a)} test={len(b)} | tong lech theo lop = "
          f"{sum(abs(ca.get(i,0)-cb.get(i,0)) for i in range(N_CLS))} | {extra}")
    print(f"  {'lop':16s} {'val':>7s} {'test':>7s} {'lech':>6s}")
    for lb in range(N_CLS):
        v, t = ca.get(lb, 0), cb.get(lb, 0)
        print(f"  {lb} {LABELS[lb]:13s} {v:7d} {t:7d} {v-t:6d}"
              + ("  LECH" if v != t else ""))
    print(f"  max/min val={max(ca.values())}/{min(ca.values())}"
          f"={max(ca.values())/max(1,min(ca.values())):.2f}x"
          f" | test={max(cb.values())}/{min(cb.values())}"
          f"={max(cb.values())/max(1,min(cb.values())):.2f}x")


def rebalance_audio(seeds=range(42, 62), n_iter=60000) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    va = is_real(pd.read_csv("data/splits/audio_wav_hq_val.csv"))
    te = is_real(pd.read_csv("data/splits/audio_wav_hq_test.csv"))
    allv = pd.concat([va, te], ignore_index=True)

    spk_counts: dict[str, Counter] = {}
    for spk, lb in zip(allv["speaker"].astype(str), allv["label"]):
        spk_counts.setdefault(spk, Counter())[int(lb)] += 1
    total = Counter(int(x) for x in allv["label"])

    best = None
    for seed in seeds:
        assign = optimize_speakers(spk_counts, total, n_iter=n_iter, seed=seed)
        a, b = split_frame(allv, assign)
        ca, cb = Counter(a["label"]), Counter(b["label"])
        diff = sum(abs(ca.get(i, 0) - cb.get(i, 0)) for i in range(N_CLS))
        score = (diff, imbalance(ca) + imbalance(cb))
        if best is None or score < best[0]:
            best = (score, a, b, seed)
    return best[1], best[2], best[3]


def rebalance_face(seeds=range(42, 142)) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Mat khong co rang buoc speaker -> dung StratifiedKFold cho chinh xac."""
    from sklearn.model_selection import StratifiedKFold
    va = is_real(pd.read_csv("data/splits/face_hq_val.csv"))
    te = is_real(pd.read_csv("data/splits/face_hq_test.csv"))
    allv = pd.concat([va, te], ignore_index=True)
    best = None
    for seed in seeds:
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
        for tr_idx, te_idx in skf.split(allv["label"], allv["label"]):
            a = allv.iloc[tr_idx].reset_index(drop=True)
            b = allv.iloc[te_idx].reset_index(drop=True)
            ca, cb = Counter(a["label"]), Counter(b["label"])
            diff = sum(abs(ca.get(i, 0) - cb.get(i, 0)) for i in range(N_CLS))
            score = (diff, imbalance(ca) + imbalance(cb))
            if best is None or score < best[0]:
                best = (score, a, b, seed)
    return best[1], best[2], best[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fva, fte, fseed = rebalance_face()
    report("Mat HQ (val/test)", fva, fte, f"seed={fseed}")

    ava, ate, aseed = rebalance_audio()
    sa = set(ava["speaker"].astype(str))
    sb = set(ate["speaker"].astype(str))
    report("Tieng WAV HQ (val/test)", ava, ate,
           f"seed={aseed} | speaker val={len(sa)} test={len(sb)} giao={len(sa & sb)}")

    if args.dry_run:
        print("\n--dry-run: KHONG ghi file.")
        return

    fva.to_csv("data/splits/face_hq_val.csv", index=False)
    fte.to_csv("data/splits/face_hq_test.csv", index=False)
    ava.to_csv("data/splits/audio_wav_hq_val.csv", index=False)
    ate.to_csv("data/splits/audio_wav_hq_test.csv", index=False)
    print("\nDa ghi 4 file manifest val/test can bang lai.")


if __name__ == "__main__":
    main()
