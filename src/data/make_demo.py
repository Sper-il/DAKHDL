"""Sinh bộ dữ liệu demo nhẹ cho `python -m src.demo`.

Mục tiêu (Bước 4.1 trong `docs/plan_remaining.md`):
  - 1 ảnh mặt 48×48 grayscale + 1 file WAV 16 kHz mono 3–5 giây
  - **Cùng label** giữa ảnh và tiếng → dễ kiểm chứng kết quả fusion
  - Mỗi mẫu < 5 MB
  - Sinh đủ bộ cho cả 10 lớp cảm xúc để trình diễn đa dạng

Chạy:
    python -m src.data.make_demo
    python -m src.data.make_demo --per-class 1 --out-dir data/processed/demo
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.models.fusion import EMOTIONS, EMOTIONS_VI

DEFAULT_FACE_CSV = "data/splits/face_hq_test.csv"
DEFAULT_AUDIO_CSV = "data/splits/audio_wav_hq_test.csv"


def _pick_row(df: pd.DataFrame, label: int, rng: np.random.Generator,
              used: set) -> pd.Series | None:
    """Chon 1 dong ngau nhien co label va chua dung."""
    cand = df.index[df["label"] == label].tolist()
    cand = [i for i in cand if i not in used]
    if not cand:
        return None
    idx = int(rng.choice(cand))
    used.add(idx)
    return df.loc[idx]


def _save_face(row: pd.Series, out_dir: Path, idx: int) -> dict:
    """Luu anh 48x48 grayscale tu file PNG (hoac tu cot pixels csv)."""
    label = int(row["label"])
    src = row.get("filepath")
    out_png = out_dir / f"face_{idx:02d}_label{label}_{EMOTIONS[label]}.png"

    if src and Path(str(src)).exists():
        img = Image.open(str(src)).convert("L")
        img = img.resize((48, 48), Image.BILINEAR)
    else:
        pix = np.array(list(map(int, str(row["pixels"]).split())),
                       dtype=np.uint8).reshape(48, 48)
        img = Image.fromarray(pix, mode="L")
    img.save(out_png)
    return {"path": str(out_png).replace("\\", "/"),
            "label": label, "emotion": EMOTIONS[label],
            "emotion_vi": EMOTIONS_VI[label], "modality": "face"}


def _save_audio(row: pd.Series, out_dir: Path, idx: int) -> dict:
    """Sao chep file WAV (chuan hoa 16 kHz mono, 3-5 giay)."""
    import soundfile as sf

    label = int(row["label"])
    src = Path(str(row["filepath"]))
    out_wav = out_dir / f"voice_{idx:02d}_label{label}_{EMOTIONS[label]}.wav"

    if not src.exists():
        return {}
    try:
        y, sr = sf.read(str(src), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != 16000:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
            sr = 16000
        # cat ngan 3-5 giay
        y = y[: 16000 * 4]
        if len(y) < 16000 * 3:          # ngan < 3s -> noi toi dai
            y = np.pad(y, (0, 16000 * 3 - len(y)))
        sf.write(str(out_wav), y, 16000, subtype="PCM_16")
    except Exception:
        shutil.copy(src, out_wav)

    return {"path": str(out_wav).replace("\\", "/"),
            "label": label, "emotion": EMOTIONS[label],
            "emotion_vi": EMOTIONS_VI[label], "modality": "audio"}


def build_demo(out_dir: str | Path = "data/processed/demo",
               face_csv: str = DEFAULT_FACE_CSV,
               audio_csv: str = DEFAULT_AUDIO_CSV,
               per_class: int = 1, seed: int = 42) -> dict:
    """Sinh bo demo va ghi manifest ``demo_manifest.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    face_df = pd.read_csv(face_csv)
    audio_df = pd.read_csv(audio_csv)

    face_used: set = set()
    audio_used: set = set()
    pairs = []

    for label in range(len(EMOTIONS)):
        for k in range(per_class):
            fr = _pick_row(face_df, label, rng, face_used)
            ar = _pick_row(audio_df, label, rng, audio_used)
            if fr is None or ar is None:
                continue
            idx = len(pairs) + 1
            f_meta = _save_face(fr, out_dir, idx)
            a_meta = _save_audio(ar, out_dir, idx)
            if not f_meta or not a_meta:
                continue
            pairs.append({"index": idx, "label": label,
                          "emotion": EMOTIONS[label],
                          "emotion_vi": EMOTIONS_VI[label],
                          "face": f_meta["path"], "audio": a_meta["path"]})

    manifest = {
        "n_pairs": len(pairs),
        "seed": seed,
        "per_class": per_class,
        "emotions": EMOTIONS,
        "pairs": pairs,
    }
    (out_dir / "demo_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description="Sinh du lieu demo")
    p.add_argument("--out-dir", default="data/processed/demo")
    p.add_argument("--face-csv", default=DEFAULT_FACE_CSV)
    p.add_argument("--audio-csv", default=DEFAULT_AUDIO_CSV)
    p.add_argument("--per-class", type=int, default=1,
                   help="So bo moi lop cam xuc")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    m = build_demo(args.out_dir, args.face_csv, args.audio_csv,
                   args.per_class, args.seed)
    print(f"[demo] xong {m['n_pairs']} cap -> {args.out_dir}")
    for pr in m["pairs"]:
        print(f"  {pr['index']:02d}  {pr['emotion']:<10} "
              f"{pr['face']}  +  {pr['audio']}")


if __name__ == "__main__":
    main()
