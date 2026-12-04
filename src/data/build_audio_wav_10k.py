"""Build nhanh audio WAV 16kHz mono 4s, 10k mau/lop (uu tien tai su dung).

Khac build_audio_10k (mel .npy): ban nay xuat file .wav chuan hoa
16kHz mono 4.0s PCM16 de train/eval truc tiep tu waveform.
- Nguon that: data/splits/audio_{train,val,test}.csv + mead_audio_{...}.csv
- Giu nguyen split theo speaker (khong tron speaker giua cac split).
- Train: copy chuan hoa + augment waveform offline (gain/noise/shift).
- Val/test: chi copy chuan hoa ban real (khong augment).
- Sinh: data/processed/audio_wav_10k/{train,val,test}/*.wav +
  data/splits/audio_wav_10k_{train,val,test}.csv (cot filepath,label,speaker,source)
  va audio_wav_hq_{train,val,test}.csv (val/test real-only, train giu du 10k/lop).

Chay: python -m src.data.build_audio_wav_10k [--target-per-class 10000]
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np

SEED = 42
LABELS = ["angry","disgust","fear","happy","sad","surprise","neutral","contempt","boredom","excited"]
SR = 16000
DUR = 4.0
N = int(SR * DUR)

def load_sources() -> dict[str, pd.DataFrame]:
    out = {}
    for sp in ("train", "val", "test"):
        frames = []
        old = Path(f"data/splits/audio_{sp}.csv")
        if old.exists():
            df = pd.read_csv(old); df["origin"] = "old"; frames.append(df)
            print(f"[wav10k][{sp}] nguon cu: {len(df)}")
        mead = Path(f"data/splits/mead_audio_{sp}.csv")
        if mead.exists():
            df = pd.read_csv(mead); df["origin"] = "mead"; frames.append(df)
            print(f"[wav10k][{sp}] MEAD: {len(df)}")
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            if "speaker" not in merged.columns:
                merged["speaker"] = "unknown"
            if "source" not in merged.columns:
                merged["source"] = merged["origin"]
            out[sp] = merged
            print(f"[wav10k][{sp}] tong that: {len(merged)} {Counter(merged['label'].tolist())}")
    return out

def load_std_wav(path: str) -> np.ndarray:
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DUR)
    y = np.pad(y, (0, max(0, N - len(y))))[:N].astype(np.float32)
    # chuan hoa peak tranh clip
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.99:
        y = (y / peak * 0.98).astype(np.float32)
    return y

def augment_wav(y: np.ndarray, rng: random.Random) -> np.ndarray:
    out = y.copy()
    # gain
    out = out * rng.uniform(0.8, 1.15)
    # time-shift
    shift = rng.randint(-int(SR*0.3), int(SR*0.3))
    out = np.roll(out, shift)
    if shift > 0:
        out[:shift] = 0
    else:
        out[shift:] = 0
    # nhieu gauss nhe theo SNR
    if rng.random() < 0.7:
        out = out + np.random.randn(N).astype(np.float32) * rng.uniform(0.001, 0.008)
    # polarity flip
    if rng.random() < 0.3:
        out = -out
    out = np.clip(out, -1.0, 1.0).astype(np.float32)
    return out

def save_wav(path: Path, y: np.ndarray):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, SR, subtype="PCM_16")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-class", type=int, default=10000)
    args = ap.parse_args()
    rng = random.Random(SEED); np.random.seed(SEED)
    srcs = load_sources()
    if not srcs:
        raise SystemExit("chua co manifest audio_*/mead_audio_*")
    need = {"train": int(args.target_per_class*0.7), "val": int(args.target_per_class*0.15), "test": int(args.target_per_class*0.15)}
    out_root = Path("data/processed/audio_wav_10k"); out_csv = Path("data/splits")
    for sp, df in srcs.items():
        d = out_root / sp; d.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for lb in range(10):
            pool = df[df["label"]==lb].to_dict("records")
            n_need = need[sp]
            if not pool:
                print(f"[wav10k][{sp}] lop {lb} ({LABELS[lb]}): KHONG CO MAU THAT -> bo qua")
                continue
            mult = n_need / len(pool)
            print(f"[wav10k][{sp}] lop {lb:2d} {LABELS[lb]:9s}: that {len(pool):5d} -> can {n_need} (x{mult:.1f})")
            for i in range(n_need):
                src = pool[i % len(pool)]
                dst = d / f"{sp}_{lb}_{i:05d}.wav"
                is_aug = i >= len(pool)
                # val/test chi giu real -> bo qua ban aug
                if sp in ("val", "test") and is_aug:
                    continue
                try:
                    if not dst.exists():
                        y = load_std_wav(str(src["filepath"]))
                        if is_aug:
                            y = augment_wav(y, rng)
                        save_wav(dst, y)
                    rows_out.append({"filepath": dst.as_posix(), "label": lb,
                                     "speaker": str(src.get("speaker","")),
                                     "source": str(src.get("source",src.get("origin","")))+("+aug" if is_aug else ""),
                                     "quality": ("aug" if is_aug else "real")})
                except Exception as e:
                    print(f"  bo qua {src.get('filepath')}: {e}")
                    continue
        pd.DataFrame(rows_out).to_csv(out_csv/f"audio_wav_10k_{sp}.csv", index=False)
        # HQ: train giu du, val/test da real-only san
        pd.DataFrame(rows_out).to_csv(out_csv/f"audio_wav_hq_{sp}.csv", index=False)
        print(f"[wav10k][{sp}] -> audio_wav_10k_{sp}.csv + audio_wav_hq_{sp}.csv ({len(rows_out)} dong)")

if __name__ == "__main__":
    main()
