"""Dựng lại manifest split (CSV) từ dữ liệu đã xử lý sẵn trong `data/processed/`.

Vì sao cần script này:
- `data/splits/` bị `.gitignore` nên máy local không có sẵn manifest.
- Nhưng `data/processed/{face_10k,audio_wav_10k}/{train,val,test}/` **có sẵn**,
  đúng cấu trúc thư mục đã chia sẵn (mỗi thư mục con = 1 lớp hoặc file đã đặt tên).
- Script này quét lại thư mục -> sinh CSV manifest chuẩn cho `src/data/*Dataset`.

CLI:
    python -m src.data.rebuild_splits_from_processed
    python -m src.data.rebuild_splits_from_processed --limit 500
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "data" / "processed"
SPLITS = REPO / "data" / "splits"

# Nhãn 7 lớp (thang chính của project) — index 0..6
LABELS_7 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
# Nhãn 10 lớp (đầy đủ, dùng khi đọc thư mục đã chia theo 10 lớp)
LABELS_10 = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
             "contempt", "boredom", "excited"]


def _label_from_dirname(name: str, labels: list[str]) -> int | None:
    """Đoán nhãn từ tên thư mục (vd `03_happy` -> 3)."""
    head = name.split("_")[0]
    try:
        idx = int(head)
    except ValueError:
        return None
    return idx if 0 <= idx < len(labels) else None


def _label_from_filename(name: str, labels: list[str]) -> int | None:
    """Đoán nhãn từ tên file (vd `train_3_00012.wav` -> 3)."""
    parts = name.split("_")
    for p in parts:
        try:
            idx = int(p)
        except ValueError:
            continue
        if 0 <= idx < len(labels):
            return idx
    return None


def _speaker_from_filename(name: str) -> str:
    """Suy speaker từ tên file audio (`train_0_00012.wav` -> `train_0`).

    File được đặt tên `{split}_{label}_{index}.wav` nên không mang thông tin
    speaker thật. Để kiểm tra leakage (notebook) không crash, ta gán
    `split_label` làm "speaker" — giá trị này **KHÔNG** phải speaker thật,
    chỉ giữ đúng cột để các bước kiểm tra chạy được.
    """
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return stem


def build_face(limit: int | None = None) -> dict[str, Path]:
    """Sinh manifest nhánh mặt từ `data/processed/face_10k/`."""
    root = PROCESSED / "face_10k"
    if not root.is_dir():
        logger.warning("Không có %s — bỏ qua nhánh mặt", root)
        return {}

    out = {}
    for sp in ("train", "val", "test"):
        d = root / sp
        if not d.is_dir():
            continue
        rows = []
        # 1) thư mục con theo lớp: `03_happy/xxx.png`
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            lb = _label_from_dirname(sub.name, LABELS_10)
            if lb is None:
                continue
            for f in sorted(sub.iterdir()):
                if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                    continue
                rows.append({"filepath": f.as_posix(), "label": lb,
                             "source": f"face_10k/{sp}"})
        # 2) file rải trực tiếp trong thư mục split
        for f in sorted(d.glob("*")):
            if not f.is_file() or f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                continue
            lb = _label_from_filename(f.name, LABELS_10)
            if lb is None:
                continue
            rows.append({"filepath": f.as_posix(), "label": lb,
                         "source": f"face_10k/{sp}"})
        if not rows:
            continue
        df = pd.DataFrame(rows)
        if limit:
            df = df.head(limit)
        p = SPLITS / f"face_10k_{sp}.csv"
        df.to_csv(p, index=False)
        out[sp] = p
        logger.info("[face] %s -> %s (%d dòng)", sp, p.name, len(df))
    return out


def build_audio(limit: int | None = None) -> dict[str, Path]:
    """Sinh manifest nhánh tiếng từ `data/processed/audio_wav_10k/` (file WAV)."""
    root = PROCESSED / "audio_wav_10k"
    if not root.is_dir():
        logger.warning("Không có %s — bỏ qua nhánh tiếng", root)
        return {}

    out = {}
    for sp in ("train", "val", "test"):
        d = root / sp
        if not d.is_dir():
            continue
        rows = []
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() != ".wav":
                continue
            lb = _label_from_filename(f.name, LABELS_10)
            if lb is None:
                continue
            rows.append({"filepath": f.as_posix(), "label": lb,
                         "speaker": _speaker_from_filename(f.name),
                         "source": f"audio_wav_10k/{sp}",
                         "quality": "real"})
        if not rows:
            continue
        df = pd.DataFrame(rows)
        if limit:
            df = df.head(limit)
        p = SPLITS / f"audio_wav_10k_{sp}.csv"
        df.to_csv(p, index=False)
        out[sp] = p
        logger.info("[audio] %s -> %s (%d dòng)", sp, p.name, len(df))
    return out


def _write_hq(out: dict[str, Path], prefix: str) -> dict[str, Path]:
    """Sinh bản HQ (chỉ 7 lớp của project) từ manifest vừa dựng.

    Tên file HQ **đúng quy ước của Colab**: `face_hq_{train,val,test}.csv` và
    `audio_wav_hq_{train,val,test}.csv` — đúng những file có trong `data.7z`
    mà notebook đọc.
    """
    so_lop = 7
    hq = {}
    for sp, p in out.items():
        df = pd.read_csv(p)
        df = df[df["label"] < so_lop].reset_index(drop=True)
        dst = SPLITS / f"{prefix}_hq_{sp}.csv"
        df.to_csv(dst, index=False)
        hq[sp] = dst
        logger.info("[hq] %s -> %s (%d dòng, %d lớp)",
                    sp, dst.name, len(df), df["label"].nunique())
    return hq


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="giới hạn số dòng mỗi split (để test nhanh)")
    args = ap.parse_args()

    SPLITS.mkdir(parents=True, exist_ok=True)
    face = build_face(args.limit)
    audio = build_audio(args.limit)
    if face:
        _write_hq(face, "face")
    if audio:
        _write_hq(audio, "audio_wav")
    logger.info("HOAN TAT — manifest ở %s", SPLITS)


if __name__ == "__main__":
    main()
