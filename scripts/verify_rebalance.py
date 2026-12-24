"""Xac minh sau khi can bang val/test: file ton tai, leakage, phan bo."""
from pathlib import Path
from collections import Counter
import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
          "contempt", "boredom", "excited"]

ok = True
for prefix in ("face_hq", "audio_wav_hq"):
    print(f"\n===== {prefix} =====")
    dfs = {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(f"data/splits/{prefix}_{s}.csv")
        dfs[s] = df
        miss = sum(1 for x in df["filepath"] if not Path(str(x)).exists())
        aug = int(df["source"].str.contains("+aug", regex=False).sum())
        c = Counter(df["label"])
        diff = ""
        print(f"  {s:5s} n={len(df):6d} aug={aug:6d} missing={miss} "
              f"max/min={max(c.values())}/{min(c.values())}")
        if miss:
            ok = False
        if s != "train" and aug:
            print(f"    LOI: {s} chua {aug} ban augment")
            ok = False
    # lech lop val vs test
    cv, ct = Counter(dfs["val"]["label"]), Counter(dfs["test"]["label"])
    d = sum(abs(cv.get(i, 0) - ct.get(i, 0)) for i in range(10))
    print(f"  tong lech lop val-test = {d}")
    for lb in range(10):
        v, t = cv.get(lb, 0), ct.get(lb, 0)
        print(f"    {lb} {LABELS[lb]:10s} val={v:5d} test={t:5d} lech={v-t:+4d}")
    # leakage speaker vs train
    if "speaker" in dfs["train"].columns:
        st = set(dfs["train"]["speaker"].dropna().astype(str))
        sv = set(dfs["val"]["speaker"].dropna().astype(str))
        se = set(dfs["test"]["speaker"].dropna().astype(str))
        print(f"  speaker: train={len(st)} val={len(sv)} test={len(se)} | "
              f"tr&va={len(st & sv)} tr&te={len(st & se)} va&te={len(sv & se)}")
        if st & sv or st & se or sv & se:
            print("    LOI: RO RI SPEAKER")
            ok = False

print("\n==> KET QUA:", "TAT CA OK" if ok else "CO VAN DE")
