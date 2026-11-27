"""Fallback: tai RAVDESS qua HuggingFace (Kaggle 403 do chua accept terms)."""
from __future__ import annotations
from pathlib import Path
import shutil

OUT = Path("data/raw/audio")

CANDIDATES = ["xbgoose/ravdess", "Narad/ravdess", "danielpavlov/ravdess"]

def main():
    have = list(OUT.rglob("*.wav")) if OUT.exists() else []
    if len(have) >= 1000:
        print(f"[ravdess-hf] da co {len(have)} wav -> bo qua")
        return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[ravdess-hf] thieu huggingface_hub")
        raise SystemExit(1)
    for repo in CANDIDATES:
        try:
            print(f"[ravdess-hf] thu {repo} ...")
            src = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["*.wav", "**/*.wav"]))
            wavs = list(src.rglob("*.wav"))
            print(f"[ravdess-hf] {repo}: thay {len(wavs)} wav")
            if not wavs:
                continue
            OUT.mkdir(parents=True, exist_ok=True)
            n = 0
            for w in wavs:
                name = w.name
                # HF thuong dat ten kieu 03-01-05-01-01-01-03.wav hoac trong thu muc Actor
                actor = None
                for part in w.parts:
                    if part.startswith("Actor_"):
                        actor = part
                        break
                if actor:
                    dst = OUT / actor / name
                else:
                    # doan speaker tu token cuoi: 03-01-05-01-01-01-03 -> 03
                    toks = w.stem.split("-")
                    spk = toks[6] if len(toks) == 7 else "unk"
                    dst = OUT / f"Actor_{spk}" / name
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(w, dst)
                n += 1
            have = list(OUT.rglob("*.wav"))
            print(f"[ravdess-hf] copy {n} moi, tong {len(have)}")
            if len(have) >= 1000:
                return
        except Exception as e:
            print(f"[ravdess-hf] {repo} loi: {e}")
            continue
    have = list(OUT.rglob("*.wav")) if OUT.exists() else []
    if len(have) < 1000:
        print(f"[ravdess-hf] chi duoc {len(have)} wav (<1000). Can tai thu cong RAVDESS vao data/raw/audio/")
        raise SystemExit(1)

if __name__ == "__main__":
    main()
