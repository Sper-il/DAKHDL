"""Sinh bieu do phan bo lop + mau mau cho bo data HQ hien tai.

Chay: python scripts/viz_plots.py
Xuat: results/eda/{face,audio}_{train,val,test}_dist.png
       results/eda/face_emotion_<i>_<label>.png
       results/eda/mel_emotion_<i>_<label>.png
       results/eda/audio_emotion_<i>_<label>.wav
       results/eda/face_sample.png, audio_mel_sample.png
"""
from __future__ import annotations
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from viz_common import (LABELS, LABELS_VI, counts_by_label, load_split)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

EDA = Path("results/eda")
EDA.mkdir(parents=True, exist_ok=True)

FACE_SETS = {"face": "face_hq", "audio": "audio_wav_hq"}


def plot_dist(counts: dict, title: str, path: Path):
    names = [f"{LABELS_VI[i]}\n({LABELS[i]})" for i in sorted(counts)]
    vals = [counts[i] for i in sorted(counts)]
    plt.figure(figsize=(10, 4.8))
    bars = plt.bar(names, vals, color="#4C72B0")
    plt.bar_label(bars, fmt="%d", fontsize=8)
    plt.xticks(rotation=15, ha="right")
    plt.ylabel("So mau")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"[viz] wrote {path}")


def main():
    stats = {}
    for mod, prefix in FACE_SETS.items():
        for split in ("train", "val", "test"):
            df = load_split(prefix, split)
            cnt = counts_by_label(df)
            n = len(df)
            stats[f"{mod}_{split}"] = {"n": n, "counts": cnt}
            plot_dist(cnt, f"{mod} {split} - Phan bo 10 cam xuc (n={n})",
                      EDA / f"{mod}_{split}_dist.png")

    # Anh mat mau cho 10 lop (tu file PNG 48x48 da xu ly)
    face_tr = load_split("face_hq", "train")
    for lb in range(10):
        sub = face_tr[face_tr["label"] == lb]
        if len(sub) == 0:
            continue
        src = Path(str(sub.iloc[0]["filepath"]))
        dst = EDA / f"face_emotion_{lb}_{LABELS[lb]}.png"
        shutil.copy(src, dst)
        print(f"[viz] face sample {dst}")

    # Mel + WAV mau cho 10 lop (tu bo WAV 16kHz chuan hoa)
    import librosa
    import numpy as np
    audio_tr = load_split("audio_wav_hq", "train")
    for lb in range(10):
        sub = audio_tr[audio_tr["label"] == lb]
        if len(sub) == 0:
            continue
        src = Path(str(sub.iloc[0]["filepath"]))
        dst_wav = EDA / f"audio_emotion_{lb}_{LABELS[lb]}.wav"
        shutil.copy(src, dst_wav)
        y, _ = librosa.load(str(src), sr=16000, mono=True, duration=4.0)
        mel = librosa.feature.melspectrogram(y=y, sr=16000, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        plt.figure(figsize=(4, 3))
        plt.imshow(mel_db, origin="lower", aspect="auto")
        plt.title(f"Mel {LABELS_VI[lb]} ({LABELS[lb]})", fontsize=10)
        plt.xlabel("Khung thoi gian")
        plt.ylabel("Bang tan Mel")
        plt.tight_layout()
        p = EDA / f"mel_emotion_{lb}_{LABELS[lb]}.png"
        plt.savefig(p, dpi=120)
        plt.close()
        print(f"[viz] audio sample {dst_wav} + {p}")

    # Anh mat / mel don le
    from PIL import Image
    im = Image.open(EDA / f"face_emotion_0_{LABELS[0]}.png").convert("L")
    plt.figure(figsize=(4, 4))
    plt.imshow(im, cmap="gray")
    plt.title(f"Anh mat mau train - {LABELS_VI[0]} ({LABELS[0]})")
    plt.axis("off")
    plt.savefig(EDA / "face_sample.png", dpi=120)
    plt.close()

    print(f"[viz] xong. Stats: {stats}")


if __name__ == "__main__":
    main()
