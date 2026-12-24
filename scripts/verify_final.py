"""Xac minh bo data sau khi don: manifest, file ton tai, phan bo lop, leakage."""
from pathlib import Path
from collections import Counter
import pandas as pd

ok = True
SPECS = [
    ("face_hq", "filepath"),
    ("audio_wav_hq", "filepath"),
    ("face_10k", "filepath"),
    ("audio_wav_10k", "filepath"),
]
for mod, col in SPECS:
    print(f"\n== {mod} ==")
    dfs = {}
    for s in ("train", "val", "test"):
        p = Path(f"data/splits/{mod}_{s}.csv")
        if not p.exists():
            print(f"  [MISSING] {p}")
            ok = False
            continue
        df = pd.read_csv(p)
        dfs[s] = df
        miss = sum(1 for x in df[col] if not Path(str(x)).exists())
        n_aug = int(df["source"].str.contains("+aug", regex=False).sum()) if "source" in df.columns else 0
        per = dict(sorted(Counter(df["label"]).items()))
        print(f"  {s:5s} {len(df):6d} dong | aug={n_aug:6d} | missing={miss} | per-lop={per}")
        if miss:
            ok = False
    # kiem tra ro ri speaker (neu co cot speaker)
    if all("speaker" in dfs[s] for s in ("train", "val", "test") if s in dfs):
        st = set(dfs["train"]["speaker"].dropna().astype(str))
        sv = set(dfs["val"]["speaker"].dropna().astype(str))
        se = set(dfs["test"]["speaker"].dropna().astype(str))
        print(f"  speaker: train={len(st)} val={len(sv)} test={len(se)} "
              f"| leak tr-va={len(st & sv)} tr-te={len(st & se)} va-te={len(sv & se)}")
        if st & sv or st & se:
            ok = False

print("\n==> KET QUA:", "TAT CA OK" if ok else "CO VAN DE")
