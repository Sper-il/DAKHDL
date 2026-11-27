"""Tien ich chung cho visualize: doc manifest, render bieu do, nhung base64."""
from __future__ import annotations
import base64
import io
from pathlib import Path

import pandas as pd
from PIL import Image

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
          "contempt", "boredom", "excited"]
LABELS_VI = ["Gian du", "Ghe tom", "So hai", "Vui ve", "Buon", "Ngac nhien",
             "Trung tinh", "Khinh bi", "Chan nan", "Hao hung"]


def img_b64(path: Path, max_side: int = 800, quality: int = 82) -> str:
    """Nhung anh JPEG base64, resize canh dai toi da max_side."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def audio_b64(path: Path) -> str:
    """Nhung file WAV base64 de phat truc tiep trong HTML offline."""
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()


def load_split(mod: str, split: str) -> pd.DataFrame:
    """Doc manifest CSV theo tieu chuan moi (cot 'filepath' cho ca 2 nhanh)."""
    p = Path(f"data/splits/{mod}_{split}.csv")
    if not p.exists():
        raise FileNotFoundError(f"thieu manifest: {p}")
    return pd.read_csv(p)


def counts_by_label(df: pd.DataFrame, n_cls: int = 10) -> dict[int, int]:
    vc = df["label"].value_counts().to_dict()
    return {i: int(vc.get(i, 0)) for i in range(n_cls)}


def quality_counts(df: pd.DataFrame) -> dict:
    if "quality" not in df.columns:
        return {}
    return {str(k): int(v) for k, v in df["quality"].value_counts().items()}


def source_counts(df: pd.DataFrame) -> dict:
    if "source" not in df.columns:
        return {}
    base = df["source"].astype(str).str.replace(r"\+aug$", "", regex=True)
    return {str(k): int(v) for k, v in base.value_counts().items()}
