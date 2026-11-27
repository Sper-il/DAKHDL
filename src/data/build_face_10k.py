"""Mo rong nhan mat len 10.000 mau / lop (10 lop = 100.000 anh).

Nguon that (uu tien doc theo thu tu nay):
  1. FER2013: data/raw/fer2013.csv (cot pixels) — 7 lop goc.
  2. Anh extra: data/raw/affectnet_face/contempt, data/raw/face_extra/{boredom,excited}.
  3. MEAD: data/MEAD_corpus/MEAD_processed/*.png (map angry->0, fear->2, happy->3,
     sad->4, surprise->5, neutral->6; bo disgust/contempt/boredom/excited vi MEAD khong co).

Chia SOURCE THAT theo 70/15/15 stratify (seed 42) TRUOC, roi augment OFFLINE
rieng trong tung split de chong leakage (ban augment cua train khong roi vao val/test).

Dich: data/processed/face_10k/{train,val,test}/{label}/*.png + manifests
  data/splits/face_10k_{train,val,test}.csv (cot filepath,label,source)

Muc tieu mac dinh: 10.000 / lop TOAN BO (train 7000 + val 1500 + test 1500).
Neu chi muon du train 10k/lop thi them --per-split.

Chay: python -m src.data.build_face_10k [--target-per-class 10000] [--per-split]
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
LABELS = ["angry","disgust","fear","happy","sad","surprise","neutral","contempt","boredom","excited"]
MEAD2LABEL = {"angry":0,"disgust":1,"fear":2,"happy":3,"sad":4,"surprised":5,"neutral":6}
RATIOS = (0.7, 0.15, 0.15)

def load_sources() -> pd.DataFrame:
    rows: list[dict] = []
    # 1. FER2013
    # 1. FER2013: uu tien fer2013.csv, fallback thu muc anh train/test (msambare/fer2013)
    fer = Path("data/raw/fer2013.csv")
    FER_MAP = {"angry":0,"disgust":1,"fear":2,"happy":3,"sad":4,"surprise":5,"neutral":6}
    if fer.exists() and fer.stat().st_size > 1_000_000:
        df = pd.read_csv(fer, usecols=lambda c: c in ("label","emotion","pixels"))
        if "emotion" in df.columns and "label" not in df.columns:
            df = df.rename(columns={"emotion":"label"})
        for _, r in df.iterrows():
            rows.append({"label":int(r["label"]),"kind":"pixels","payload":str(r["pixels"]),"source":"fer2013"})
        print(f"[face10k] FER2013 csv: {len(df)}")
    else:
        fer_img = Path("E:/DAKHDL/data/.cache/kagglehub/datasets/msambare/fer2013/versions/1")
        n_img = 0
        if fer_img.exists():
            for split in ("train","test"):
                for emo, lb in FER_MAP.items():
                    d = fer_img/split/emo
                    if not d.exists(): continue
                    for f in d.glob("*.jpg"):
                        rows.append({"label":lb,"kind":"file","payload":f.as_posix(),"source":"fer2013"})
                        n_img += 1
            print(f"[face10k] FER2013 image-folder: {n_img}")
        if n_img == 0:
            print("[face10k] thieu data/raw/fer2013.csv -> bo qua")
    # 2. extra contempt/boredom/excited (anh roi)
    extra_map = {7:Path("data/raw/affectnet_face/contempt"),8:Path("data/raw/face_extra/boredom"),9:Path("data/raw/face_extra/excited")}
    for lb, d in extra_map.items():
        if d.exists():
            fs=[f for f in d.glob("*.*") if f.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".webp")]
            for f in fs: rows.append({"label":lb,"kind":"file","payload":f.as_posix(),"source":f"extra_{LABELS[lb]}"})
            print(f"[face10k] extra {LABELS[lb]}: {len(fs)}")
    # 3. MEAD png
    mead = Path("data/MEAD_corpus/MEAD_processed")
    if mead.exists():
        import re
        pat=re.compile(r"^(M\d+|W\d+)_(\w+)_level\d_\d+")
        n=0
        for p in mead.glob("*.png"):
            base=p.stem.split("_fg")[0]
            m=pat.match(base)
            if not m: continue
            emo=m.group(2)
            key="surprised" if emo=="surprised" else emo
            if key not in MEAD2LABEL: continue
            rows.append({"label":MEAD2LABEL[key],"kind":"file","payload":p.as_posix(),"source":"mead"})
            n+=1
        print(f"[face10k] MEAD png: {n}")
    df=pd.DataFrame(rows)
    print("[face10k] tong that:",len(df),Counter(df["label"].tolist()) if len(df) else {})
    return df

def to_pil(row) -> Image.Image:
    if row["kind"]=="pixels":
        arr=np.fromstring(str(row["payload"]),sep=" ",dtype=np.uint8).reshape(48,48)
        return Image.fromarray(arr).convert("L")
    im=Image.open(row["payload"]).convert("L")
    w,h=im.size
    if min(w,h)!=max(w,h):  # anh rong (boredom) -> center-crop
        s=min(w,h); im=im.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s))
    return im.resize((48,48),Image.BILINEAR)

def augment(im: Image.Image, rng: random.Random) -> Image.Image:
    import torchvision.transforms.functional as F
    import torchvision.transforms as T
    a=np.array(im)
    # flip
    if rng.random()<0.5: a=np.fliplr(a).copy()
    im2=Image.fromarray(a)
    angle=rng.uniform(-12,12); dx=rng.uniform(-0.06,0.06)*48; dy=rng.uniform(-0.06,0.06)*48
    im2=T.functional.affine(im2,angle=angle,translate=(dx,dy),scale=rng.uniform(0.94,1.06),shear=rng.uniform(-6,6))
    # sang/tuong phan + nhieu gauss nhe
    arr=np.asarray(im2).astype(np.float32)
    arr*=rng.uniform(0.85,1.15); arr+=rng.uniform(-12,12)
    if rng.random()<0.4: arr+=rng.gauss(0,5)*np.random.randn(48,48)
    return Image.fromarray(np.clip(arr,0,255).astype(np.uint8))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--target-per-class",type=int,default=10000)
    ap.add_argument("--per-split",action="store_true",help="10k/lop RIENG tung split (mac dinh: 10k/lop tong 3 split)")
    args=ap.parse_args()
    rng=random.Random(SEED); np.random.seed(SEED)
    df=load_sources()
    if len(df)==0: raise SystemExit("khong co nguon that nao")
    # split source THAT truoc
    tr,tmp=train_test_split(df,test_size=1-RATIOS[0],random_state=SEED,stratify=df["label"])
    va,te=train_test_split(tmp,test_size=RATIOS[2]/(RATIOS[1]+RATIOS[2]),random_state=SEED,stratify=tmp["label"])
    splits={"train":tr.reset_index(drop=True),"val":va.reset_index(drop=True),"test":te.reset_index(drop=True)}
    if args.per_split:
        need={"train":args.target_per_class,"val":args.target_per_class,"test":args.target_per_class}
    else:
        need={"train":int(args.target_per_class*0.7),"val":int(args.target_per_class*0.15),"test":int(args.target_per_class*0.15)}
    out_root=Path("data/processed/face_10k"); out_csv=Path("data/splits")
    for sp in ("train","val","test"):
        sub=splits[sp]
        have=Counter(sub["label"].tolist())
        rows_out=[]
        for lb in range(10):
            pool=sub[sub["label"]==lb].to_dict("records")
            d=out_root/sp/f"{lb:02d}_{LABELS[lb]}"; d.mkdir(parents=True,exist_ok=True)
            n_need=need[sp]
            if not pool:
                print(f"[face10k][{sp}] lop {lb} ({LABELS[lb]}): KHONG CO MAU THAT -> can tai them, tam bo qua"); continue
            for i in range(n_need):
                src=pool[i%len(pool)]
                base=to_pil(src)
                im=base if i<len(pool) else augment(base,rng)
                dst=d/f"{sp}_{lb}_{i:05d}.png"
                if not dst.exists(): im.save(dst)
                rows_out.append({"filepath":dst.as_posix(),"label":lb,"source":src["source"]+("+aug" if i>=len(pool) else "")})
            print(f"[face10k][{sp}] lop {lb:2d} {LABELS[lb]:9s}: that {have.get(lb,0):5d} -> can {n_need} (x{n_need/max(1,have.get(lb,1)):.1f})")
        pd.DataFrame(rows_out).to_csv(out_csv/f"face_10k_{sp}.csv",index=False)
        print(f"[face10k][{sp}] -> {out_csv/f'face_10k_{sp}.csv'} ({len(rows_out)} dong)")

if __name__=="__main__": main()
