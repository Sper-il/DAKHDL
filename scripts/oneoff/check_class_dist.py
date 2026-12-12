"""Kiem tra phan bo lop giua val va test (face + audio)."""
import pandas as pd

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

for mod, pre in [("face", "face_hq"), ("audio", "audio_wav_hq")]:
    print(f"=== {mod} ===")
    v = pd.read_csv(f"data/splits/{pre}_val.csv")
    t = pd.read_csv(f"data/splits/{pre}_test.csv")
    cv = v["label"].value_counts().to_dict()
    ct = t["label"].value_counts().to_dict()
    print(f"{'lop':<10}{'val':>8}{'test':>8}{'lech':>8}")
    tot = 0
    for i, lb in enumerate(LABELS):
        a, b = int(cv.get(i, 0)), int(ct.get(i, 0))
        tot += abs(a - b)
        flag = "  <-- lech" if a != b else ""
        print(f"{lb:<10}{a:>8}{b:>8}{a-b:>8}{flag}")
    print(f"{'TONG':<10}{len(v):>8}{len(t):>8}{len(v)-len(t):>8}   "
          f"tong lech lop = {tot}")
    print()
