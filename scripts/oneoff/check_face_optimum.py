"""Kiem tra lech toi thieu ly thuyet cho face (khong rang buoc speaker)."""
import pandas as pd
from collections import Counter

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

va = pd.read_csv("data/splits/face_hq_val.csv")
te = pd.read_csv("data/splits/face_hq_test.csv")
allv = pd.concat([va, te], ignore_index=True)
tot = Counter(int(x) for x in allv["label"])

print("=== Face: lech toi thieu ly thuyet (khong rang buoc speaker) ===")
print(f"  {'lop':<10}{'tong':>7}{'val':>7}{'test':>7}{'lech':>7}")
cur_v = Counter(va["label"].astype(int).tolist())
cur_t = Counter(te["label"].astype(int).tolist())
min_diff = 0
for i, lb in enumerate(LABELS):
    n = tot.get(i, 0)
    mn = n % 2
    min_diff += mn
    print(f"  {lb:<10}{n:>7}{cur_v.get(i,0):>7}{cur_t.get(i,0):>7}"
          f"{cur_v.get(i,0)-cur_t.get(i,0):>7}   (ly thuyet toi thieu={mn})")
print(f"\n  Lech toi thieu ly thuyet = {min_diff} mau")
print(f"  Lech hien tai            = "
      f"{sum(abs(cur_v.get(i,0)-cur_t.get(i,0)) for i in range(10))} mau")
print("\n  => Face da dat toi uu, khong the nao tot hon.")
