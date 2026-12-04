"""Tach bo HQ (chat luong cao nhat) tu bo 10k hien co, khong build lai anh/mel.

Van de cua bo 10k hien tai:
- val/test lan ca ban augment (vd disgust mat val chi 82 that + 1418 aug).
  Do kha nang tong quat ao, tune sai model.
- 3 lop mat contempt/boredom/excited la proxy tu disgust/neutral/happy.

Bo HQ giu nguyen train 10k/lop (de du so luong nhu yeu cau), nhung:
- val/test CHI GIU BAN REAL (source khong chua '+aug').
- train giu nguyen real+aug + kem trong so lop (class weight) vi lop hiem
  van lech so mau that.
- Giu nguyen split chong leakage: audio da split theo speaker (train 191 /
  val 37 / test 40, giao rong); mat da chia source that truoc roi moi augment
  rieng tung split.

Sinh:
  data/splits/face_hq_{train,val,test}.csv
  data/splits/audio_hq_{train,val,test}.csv
  (cot quality: real / aug / proxy)

Chay: python -m src.data.make_hq_splits
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from collections import Counter

LABELS = ["angry","disgust","fear","happy","sad","surprise","neutral","contempt","boredom","excited"]
# lop mat nao la proxy (copy tu cam xuc khac)
PROXY_FACE = {7: "proxy tu FER disgust", 8: "proxy tu FER neutral", 9: "proxy tu FER happy"}

def build(mod: str, cols_file: str):
    out = {}
    for sp in ("train", "val", "test"):
        src = Path(f"data/splits/{mod}_10k_{sp}.csv")
        df = pd.read_csv(src)
        is_aug = df["source"].str.contains("+aug", regex=False)
        df["quality"] = "real"
        df.loc[is_aug, "quality"] = "aug"
        if mod == "face":
            for lb, note in PROXY_FACE.items():
                m = (df["label"] == lb)
                df.loc[m, "quality"] = df.loc[m, "quality"] + "|proxy:" + note
        if sp == "train":
            hq = df  # train giu tat ca de du 10k/lop
        else:
            hq = df[~is_aug].copy()  # val/test chi real
        dst = Path(f"data/splits/{mod}_hq_{sp}.csv")
        hq.to_csv(dst, index=False)
        out[sp] = hq
        cnt = Counter(hq["label"].tolist())
        print(f"[{mod}-hq][{sp}] tong {len(hq)} real {(hq['quality'].str.contains('real').sum())} "
              f"aug {(hq['quality'].str.contains('aug').sum())} -> {dst.name}")
        print(f"  per-lop: {dict(sorted(cnt.items()))}")
    return out

def class_weights(train: pd.DataFrame):
    cnt = Counter(train["label"].tolist())
    total = len(train)
    w = {lb: round(total / (len(cnt) * cnt.get(lb, 1)), 4) for lb in range(10)}
    return w

def main():
    face = build("face", "filepath")
    audio = build("audio", "mel_path")
    print("[hq] class weights (train, de dung WeightedCE):")
    print("  face:", class_weights(face["train"]))
    print("  audio:", class_weights(audio["train"]))
    print("[hq] XONG. Train dung _hq_train (10k/lop), eval chi tren _hq_val/test (real-only).")

if __name__ == "__main__":
    main()
