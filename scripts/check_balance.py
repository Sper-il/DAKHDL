"""So sanh phan bo lop giua cac split, tim lech lech."""
from pathlib import Path
from collections import Counter
import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
          "contempt", "boredom", "excited"]

SETS = {"face_hq": "Mat HQ", "face_10k": "Mat 10k goc",
        "audio_wav_hq": "Tieng WAV HQ"}

for prefix, name in SETS.items():
    print(f"\n===== {name} =====")
    dfs = {}
    for s in ("train", "val", "test"):
        p = Path(f"data/splits/{prefix}_{s}.csv")
        if not p.exists():
            continue
        dfs[s] = pd.read_csv(p)
    if "val" not in dfs or "test" not in dfs:
        print("  thieu split")
        continue
    cv = Counter(dfs["val"]["label"])
    ct = Counter(dfs["test"]["label"])
    print(f"  tong: val={len(dfs['val'])} test={len(dfs['test'])} "
          f"| chenh={len(dfs['val'])-len(dfs['test'])}")
    print(f"  {'lop':16s} {'val':>7s} {'test':>7s} {'lech':>6s}")
    for lb in range(10):
        v, t = cv.get(lb, 0), ct.get(lb, 0)
        flag = "  <-- LECH" if v != t else ""
        print(f"  {lb} {LABELS[lb]:13s} {v:7d} {t:7d} {v-t:6d}{flag}")
    # do lech tong theo lop giua cac split (khong chia deu)
    print(f"  max/min val  = {max(cv.values())}/{min(cv.values())} "
          f"= {max(cv.values())/max(1,min(cv.values())):.1f}x")
    print(f"  max/min test = {max(ct.values())}/{min(ct.values())} "
          f"= {max(ct.values())/max(1,min(ct.values())):.1f}x")
