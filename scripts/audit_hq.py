"""Audit tong the bo data HQ."""
from pathlib import Path
import pandas as pd
from collections import Counter
import zipfile

LABELS = ["angry","disgust","fear","happy","sad","surprise","neutral","contempt","boredom","excited"]

def audit_csv(path, file_col):
    p = Path(path)
    if not p.exists():
        print(f"[MISS] {path} khong ton tai")
        return None
    df = pd.read_csv(p)
    print(f"\n== {path} : {len(df)} dong, cot {list(df.columns)}")
    print("  per-label:", dict(sorted(Counter(df['label']).items())))
    if 'quality' in df.columns:
        print("  per-quality:", dict(Counter(df['quality'])))
    if 'source' in df.columns:
        print("  per-source(top):", dict(Counter(df['source']).most_common(12)))
        n_aug = df['source'].str.contains('+aug', regex=False).sum()
        print(f"  so dong +aug: {n_aug} ({n_aug/len(df)*100:.1f}%)")
    # kiem tra file ton tai (sample 500 + full count nhanh bang exists)
    miss = 0
    checked = 0
    # full check exists (nhanh, chi stat)
    for fp in df[file_col].tolist():
        checked += 1
        if not Path(fp).exists():
            miss += 1
    print(f"  file {file_col}: checked {checked}, missing {miss}")
    if miss > 0:
        print("  VD missing:", df[~df[file_col].apply(lambda x: Path(x).exists())][file_col].head(5).tolist())
    return df

print("===== 1. FACE HQ =====")
ftr = audit_csv("data/splits/face_hq_train.csv", "filepath")
fva = audit_csv("data/splits/face_hq_val.csv", "filepath")
fte = audit_csv("data/splits/face_hq_test.csv", "filepath")

print("\n===== 2. AUDIO HQ =====")
atr = audit_csv("data/splits/audio_hq_train.csv", "mel_path")
ava = audit_csv("data/splits/audio_hq_val.csv", "mel_path")
ate = audit_csv("data/splits/audio_hq_test.csv", "mel_path")

print("\n===== 3. LEAKAGE SPEAKER (audio HQ) =====")
try:
    s_tr=set(atr['speaker'].dropna().astype(str)); s_va=set(ava['speaker'].dropna().astype(str)); s_te=set(ate['speaker'].dropna().astype(str))
    print(f"  train speakers={len(s_tr)} val={len(s_va)} test={len(s_te)}")
    print(f"  giao train-val={len(s_tr&s_va)} train-test={len(s_tr&s_te)} val-test={len(s_va&s_te)}")
    if len(s_tr&s_va)==0 and len(s_tr&s_te)==0:
        print("  OK: khong ro ri speaker")
    else:
        print("  NGUY HIEM: trung speaker giua cac split!")
except Exception as e:
    print("  loi check speaker:", e)

print("\n===== 4. NGUON THAT GOC =====")
for q in ["data/splits/audio_files.csv","data/splits/audio_train.csv","data/splits/audio_val.csv","data/splits/audio_test.csv",
          "data/splits/mead_audio_train.csv","data/splits/mead_audio_val.csv","data/splits/mead_audio_test.csv"]:
    pp = Path(q)
    if pp.exists():
        d = pd.read_csv(pp)
        col = 'label' if 'label' in d.columns else ('emotion' if 'emotion' in d.columns else list(d.columns)[0])
        print(f"  {q}: {len(d)} dong per-{col}={dict(sorted(Counter(d[col]).items()))}")
    else:
        print(f"  [MISS] {q}")

print("\n===== 5. THU MUC PROCESSED =====")
for d in ["data/processed/face_10k","data/processed/audio_10k","data/raw/crema","data/raw/asvp","data/MEAD_corpus","data/MEAD","data/raw/fer2013.csv"]:
    pp = Path(d)
    if pp.is_dir():
        n = sum(1 for _ in pp.rglob("*") if _.is_file())
        print(f"  DIR {d}: {n} files")
    elif pp.is_file():
        print(f"  FILE {d}: {pp.stat().st_size/1e6:.1f} MB")
    else:
        print(f"  [MISS] {d}")

print("\n===== 6. MEAD ZIPs =====")
for zf in ["data/MEAD_features.zip","data/MEAD_corpus.zip","data/MEAD_test_wavs.zip"]:
    pp = Path(zf)
    if pp.exists():
        print(f"  {zf}: {pp.stat().st_size/1e6:.1f} MB")
        try:
            z = zipfile.ZipFile(pp)
            names = z.namelist()
            print(f"    -> {len(names)} entries, vd: {names[:3]}")
            txts = [n for n in names if n.endswith('.txt')]
            if txts:
                print(f"    txt: {txts}")
                for t in txts[:3]:
                    content = z.read(t).decode('utf-8', errors='ignore').splitlines()
                    print(f"      {t}: {len(content)} dong, vd: {content[:2]}")
        except Exception as e:
            print(f"    loi doc zip: {e}")
    else:
        print(f"  [MISS] {zf}")

print("\n===== 7. MAT DISGUST HIEM (vi du) =====")
try:
    print("  face_hq_val disgust:", (fva['label']==1).sum(), "dong")
    print("   source:", dict(Counter(fva[fva['label']==1]['source'])))
    print("  face_hq_train disgust real/aug:", ((ftr['label']==1)&(~ftr['source'].str.contains('+aug',regex=False))).sum(), "/", ((ftr['label']==1)&(ftr['source'].str.contains('+aug',regex=False))).sum())
except Exception as e:
    print("  loi:", e)

print("\nAUDIT XONG.")
