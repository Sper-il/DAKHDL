"""Tai RAVDESS (nhanh tieng 7 lop goc) vao data/raw/audio.

Nguon: Kaggle uwrfk mock... thu lan luot:
  1. ejlok1/ravdess-emotional-speech-audio (ban pho bien, 1440 wav)
  2. HuggingFace xbgoose/ravdess (fallback)
Cache chuyen sang E de do day o C.
Chay: python -m src.data.download_ravdess
"""
from __future__ import annotations
import os, shutil, zipfile
from pathlib import Path

OUT = Path("data/raw/audio")
CACHE = Path("E:/DAKHDL/data/.cache/kagglehub")
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("KAGGLEHUB_CACHE", str(CACHE))

CANDIDATES = ["ejlok1/ravdess-emotional-speech-audio", "uwrfk/ravdess-emotional-speech-audio"]

def _copy_wavs(src: Path) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for w in src.rglob("*.wav"):
        # giu cau truc Actor_XX/ten.wav neu co
        try:
            rel = w.relative_to(src)
        except Exception:
            rel = Path(w.name)
        # neu file nam sau trong thu muc goc, rut gon con 2 cap cuoi
        parts = w.parts
        if "Actor_" in str(w):
            idx = next(i for i,p in enumerate(parts) if p.startswith("Actor_"))
            rel = Path(*parts[idx:])
        dst = OUT / rel if len(rel.parts) > 1 else OUT / w.name
        # tranh trung ten: rav-...; giu nguyen neu la Actor_XX
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(w, dst)
        n += 1
    return n

def main():
    have = list(OUT.rglob("*.wav")) if OUT.exists() else []
    if len(have) >= 1000:
        print(f"[ravdess] da co {len(have)} wav -> bo qua")
        return
    try:
        import kagglehub
    except ImportError:
        print("[ravdess] thieu kagglehub")
        raise SystemExit(1)
    for repo in CANDIDATES:
        try:
            print(f"[ravdess] thu {repo} ...")
            src = Path(kagglehub.dataset_download(repo))
            print(f"[ravdess] cache: {src}")
            n = _copy_wavs(src)
            print(f"[ravdess] copy {n} file moi -> {OUT}")
            have = list(OUT.rglob("*.wav"))
            print(f"[ravdess] tong {len(have)} wav")
            if len(have) >= 1000:
                return
        except Exception as e:
            print(f"[ravdess] {repo} loi: {e}")
            continue
    print("[ravdess] HUONG DAN THU CONG:")
    print("  1. Vao https://www.kaggle.com/datasets/ejlok1/ravdess-emotional-speech-audio tai zip")
    print("  2. Giai nen cac thu muc Actor_XX vao data/raw/audio/")
    raise SystemExit(1)

if __name__ == "__main__":
    main()
