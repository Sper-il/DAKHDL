"""Cấu hình, hằng số và tiện ích chung cho pipeline EDA dữ liệu thô."""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "eda"
PLOTS = OUT / "plots"
CASCADE_PATH = ROOT / "haarcascade_frontalface_default.xml"
CACHE_PATH = OUT / "_records_cache.json"

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_VI = {
    "angry": "Tức giận",
    "disgust": "Ghê tởm",
    "fear": "Sợ hãi",
    "happy": "Vui vẻ",
    "sad": "Buồn",
    "surprise": "Ngạc nhiên",
    "neutral": "Trung tính",
}

DATASETS = {
    "face_train": {"dir": RAW / "face_train", "modality": "image"},
    "face_test": {"dir": RAW / "face_test", "modality": "image"},
    "audio_train": {"dir": RAW / "audio_train", "modality": "audio"},
    "audio_test": {"dir": RAW / "audio_test", "modality": "audio"},
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# Ngưỡng chất lượng đã hiệu chỉnh theo phân phối của 4 bộ thô, ghi rõ trong báo cáo.
BLUR_LAPLACIAN_VAR = 50.0          # Laplacian var thấp -> ảnh mờ
NOISE_MAD_SIGMA = 4.0              # sigma nhiễu ước lượng từ bộ lọc trung vị 3x3
DARK_MEAN = 60.0                   # độ sáng trung bình thấp
BRIGHT_MEAN = 200.0                # độ sáng trung bình cao
LOW_CONTRAST_STD = 25.0            # độ lệch chuẩn xám thấp
SILENCE_DBFS = -40.0               # ngưỡng khoảng lặng
LOW_VOLUME_DBFS = -40.0            # RMS quá nhỏ
HIGH_VOLUME_DBFS = -3.0            # RMS quá lớn / gần clip
CLIP_THRESHOLD = 0.99              # tỷ lệ mẫu chạm ngưỡng +/-1.0
AUDIO_NOISE_FLOOR_DBFS = -60.0     # nền nhiễu (khung yên tĩnh nhất) quá cao
AUDIO_NOISE_FRAME_RATIO = 0.10     # xét 10% khung thấp nhất


def configure_matplotlib() -> None:
    font_path = Path(r"C:\Windows\Fonts\arial.ttf")
    if font_path.exists():
        from matplotlib import font_manager

        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 110
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(folder: Path, valid_exts: set[str]) -> tuple[list[Path], list[dict[str, str]]]:
    files: list[Path] = []
    others: list[dict[str, str]] = []
    for root, _, names in os.walk(folder):
        for name in sorted(names):
            p = Path(root) / name
            ext = p.suffix.lower()
            rel = p.relative_to(folder).as_posix()
            label = p.parent.name if p.parent != folder else "(root)"
            if ext in valid_exts:
                files.append(p)
            else:
                others.append({"path": rel, "label": label, "ext": ext or "(none)"})
    files.sort(key=lambda p: p.relative_to(folder).as_posix())
    return files, others


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values, dtype="float64")
    keys = ["min", "p01", "p05", "q1", "median", "mean", "q3", "p95", "p99", "max"]
    vals = [
        a.min(), np.percentile(a, 1), np.percentile(a, 5), np.percentile(a, 25),
        np.percentile(a, 50), a.mean(), np.percentile(a, 75), np.percentile(a, 95),
        np.percentile(a, 99), a.max(),
    ]
    return {k: round(float(v), 4) for k, v in zip(keys, vals)}


def imbalance_metrics(counts: dict[str, int]) -> dict[str, Any]:
    vals = np.array([counts.get(e, 0) for e in EMOTIONS], dtype="float64")
    total = float(vals.sum())
    if total == 0:
        return {}
    p = vals[vals > 0] / total
    gini = float(np.sum(np.abs(p[:, None] - p[None, :])) / (2 * len(p) * np.sum(p)))
    entropy = float(-np.sum(p * np.log(p)))
    ratio = float(vals.max() / max(vals.min(), 1))
    return {
        "gini": round(gini, 4),
        "shannon_entropy": round(entropy, 4),
        "shannon_max": round(math.log(len(EMOTIONS)), 4),
        "normalized_entropy": round(entropy / math.log(len(EMOTIONS)), 4),
        "max_class": EMOTIONS[int(np.argmax(vals))],
        "min_class": EMOTIONS[int(np.argmin(vals))],
        "max_min_ratio": round(ratio, 2),
        "severity": "nghiêm trọng" if ratio >= 20 else "trung bình" if ratio >= 5 else "thấp",
    }


def duplicate_groups(records: list[dict[str, Any]]) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for r in records:
        h = r.get("sha256")
        if h:
            groups.setdefault(h, []).append(r["path"])
    return [paths for paths in groups.values() if len(paths) > 1]


def safe_mean(values: list[float]) -> float:
    return round(float(np.mean(values)), 4) if values else 0.0


def cross_dataset_check(records_map: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """So sánh hash SHA-256 giữa các cặp bộ cùng modality."""
    pairs: dict[str, Any] = {}
    for group_name, names in [("image", ["face_train", "face_test"]), ("audio", ["audio_train", "audio_test"])]:
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ha = {r["path"]: r["sha256"] for r in records_map[a] if r.get("sha256")}
                hb = {r["path"]: r["sha256"] for r in records_map[b] if r.get("sha256")}
                inv: dict[str, list[str]] = {}
                for p, h in hb.items():
                    inv.setdefault(h, []).append(p)
                collisions = {h: [pa] + inv[h] for pa, h in ha.items() if h in inv}
                pairs[f"{a}__vs__{b}"] = {
                    "modality": group_name,
                    "count": len(collisions),
                    "examples": dict(list(collisions.items())[:10]),
                }
    return {
        "pairs": pairs,
        "total_cross_collisions": sum(v["count"] for v in pairs.values()),
        "conclusion": (
            "Không có file trùng lặp giữa các bộ cùng modality (kiểm tra bằng SHA-256)."
            if sum(v["count"] for v in pairs.values()) == 0
            else "Phát hiện file trùng lặp giữa các bộ cùng modality."
        ),
    }


def label_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    label_counts = Counter(r["label"] for r in records)
    counts = {e: int(label_counts.get(e, 0)) for e in EMOTIONS}
    total = len(records)
    return {
        "total_files": total,
        "label_counts": counts,
        "unexpected_labels": {k: v for k, v in label_counts.items() if k not in EMOTIONS},
        "label_percentages": {e: round(100 * counts[e] / max(total, 1), 2) for e in EMOTIONS},
        "imbalance": imbalance_metrics(counts),
    }
