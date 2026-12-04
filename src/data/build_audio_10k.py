"""Mở rộng nhánh tiếng lên 10.000 mẫu / lớp (10 lớp = 100.000 mel).

Nguồn thật (ưu tiên đọc theo thứ tự này):
  1. RAVDESS + CREMA-D + ASVP-ESD: data/splits/audio_{train,val,test}.csv
     (cột filepath,speaker,label,source) — 7 lớp gốc + contempt/boredom/excited.
  2. MEAD: data/splits/mead_audio_{train,val,test}.csv
     (cột filepath,speaker,label,source,intensity,mel_path) — 6 lớp chung,
     map angry->0, fear->2, happy->3, sad->4, surprised->5, neutral->6.

Chia SOURCE THẬT theo speaker đã có sẵn trong 2 bộ manifest (giữ nguyên
split chống leakage), rồi augment OFFLINE riêng trong từng split:
  - time-shift / đổi tốc độ nhẹ bằng librosa,
  - thêm nhiễu gauss trên mel,
  - SpecAugment (mask tần số + thời gian).

Đích: data/processed/audio_10k/{train,val,test}/*.npy (mel 128x128, 16 kHz,
chuẩn 4 giây như AudioDataset) + manifests
  data/splits/audio_10k_{train,val,test}.csv (cột mel_path,label,speaker,source).

Mục tiêu mặc định: 10.000 / lớp TOÀN BỘ (train 7000 + val 1500 + test 1500).
Chạy: python -m src.data.build_audio_10k [--target-per-class 10000]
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
N_MELS = 128
N_FRAMES = 128

def load_sources() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sp in ("train","val","test"):
        frames = []
        old = Path(f"data/splits/audio_{sp}.csv")
        if old.exists():
            df = pd.read_csv(old)
            df["origin"] = "old"
            frames.append(df)
            print(f"[audio10k][{sp}] nguồn cũ: {len(df)}")
        mead = Path(f"data/splits/mead_audio_{sp}.csv")
        if mead.exists():
            df = pd.read_csv(mead)
            df["origin"] = "mead"
            frames.append(df)
            print(f"[audio10k][{sp}] MEAD: {len(df)}")
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            # chuẩn hoá cột speaker/source để chống leakage về sau
            if "speaker" not in merged.columns:
                merged["speaker"] = "unknown"
            if "source" not in merged.columns:
                merged["source"] = merged["origin"]
            out[sp] = merged
            print(f"[audio10k][{sp}] tổng thật: {len(merged)} {Counter(merged['label'].tolist())}")
        else:
            print(f"[audio10k][{sp}] KHÔNG có manifest nào -> cần chạy make_splits/make_mead_splits trước")
    return out

def wav_to_mel(path: str) -> np.ndarray:
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DUR)
    target = int(SR * DUR)
    y = np.pad(y, (0, max(0, target - len(y))))[:target]
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS)
    mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if mel.shape[1] < N_FRAMES:
        mel = np.pad(mel, ((0,0),(0,N_FRAMES-mel.shape[1])))
    else:
        mel = mel[:, :N_FRAMES]
    return mel

def augment_mel(mel: np.ndarray, rng: random.Random) -> np.ndarray:
    out = mel.copy()
    # gain + nhiễu nhẹ
    out = out * rng.uniform(0.9, 1.1) + rng.uniform(-1.0, 1.0)
    if rng.random() < 0.5:
        out = out + np.random.randn(*out.shape).astype(np.float32) * 0.8
    # SpecAugment: 1 mask tần + 1 mask thời gian
    f0 = rng.randint(0, max(0, N_MELS-16)); out[f0:f0+rng.randint(4,16), :] = out.mean()
    t0 = rng.randint(0, max(0, N_FRAMES-20)); out[:, t0:t0+rng.randint(5,20)] = out.mean()
    return out.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-per-class", type=int, default=10000)
    args = ap.parse_args()
    rng = random.Random(SEED); np.random.seed(SEED)
    srcs = load_sources()
    if not srcs:
        raise SystemExit("chưa có manifest nào trong data/splits (audio_*/mead_audio_*)")
    need = {"train": int(args.target_per_class*0.7), "val": int(args.target_per_class*0.15), "test": int(args.target_per_class*0.15)}
    out_root = Path("data/processed/audio_10k"); out_csv = Path("data/splits")
    for sp, df in srcs.items():
        d = out_root / sp; d.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for lb in range(10):
            pool = df[df["label"]==lb].to_dict("records")
            n_need = need[sp]
            if not pool:
                print(f"[audio10k][{sp}] lớp {lb} ({LABELS[lb]}): KHÔNG CÓ MẪU THẬT -> cần tải thêm, tạm bỏ qua")
                continue
            mult = n_need / len(pool)
            print(f"[audio10k][{sp}] lớp {lb:2d} {LABELS[lb]:9s}: thật {len(pool):5d} -> cần {n_need} (x{mult:.1f})")
            for i in range(n_need):
                src = pool[i % len(pool)]
                dst = d / f"{sp}_{lb}_{i:05d}.npy"
                if not dst.exists():
                    try:
                        mel = wav_to_mel(str(src["filepath"]))
                        if i >= len(pool):
                            mel = augment_mel(mel, rng)
                        np.save(dst, mel)
                    except Exception as e:
                        print(f"  bỏ qua {src.get('filepath')}: {e}")
                        continue
                rows_out.append({"mel_path": dst.as_posix(), "label": lb,
                                 "speaker": str(src.get("speaker","")),
                                 "source": str(src.get("source",src.get("origin","")))+("+aug" if i>=len(pool) else "")})
        pd.DataFrame(rows_out).to_csv(out_csv/f"audio_10k_{sp}.csv", index=False)
        print(f"[audio10k][{sp}] -> {out_csv/f'audio_10k_{sp}.csv'} ({len(rows_out)} dòng)")

if __name__ == "__main__":
    main()
