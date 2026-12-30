"""Cấu hình Bước 4: Dataset / DataLoader đọc từ data/processed.

Mọi đường dẫn, nhãn và thống kê chuẩn hóa đều lấy từ đầu ra của bước tiền xử lý
(data/processed/*_index.csv và preprocess_stats.json) để loader không tự fit
thống kê trên validation/test, tránh leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..common import EMOTIONS, ROOT
from ..preprocess.config import LABEL_TO_INDEX, PROCESSED_DIR

STATS_PATH = PROCESSED_DIR / "preprocess_stats.json"

# Dataset -> (modality, các split hợp lệ trong data/processed)
DATASET_SPLITS: dict[str, tuple[str, tuple[str, ...]]] = {
    "face_train": ("image", ("train", "validation")),
    "face_test": ("image", ("test",)),
    "audio_train": ("audio", ("train", "validation")),
    "audio_test": ("audio", ("test",)),
}

IMAGENET_MEAN_01 = (0.485, 0.456, 0.406)
IMAGENET_STD_01 = (0.229, 0.224, 0.225)


def load_preprocess_stats(path: Path = STATS_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}. Hãy chạy lại bước tiền xử lý trước.")
    return json.loads(path.read_text(encoding="utf-8"))


def image_normalization(
    stats: dict[str, Any], mode: str = "dataset"
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """mode: 'dataset' (mean/std của face_train train), 'imagenet', hoặc 'none' ([0,1])."""
    if mode == "dataset":
        block = stats["image_normalization"]
        return tuple(block["mean_01"]), tuple(block["std_01"])  # type: ignore[return-value]
    if mode == "imagenet":
        return IMAGENET_MEAN_01, IMAGENET_STD_01
    if mode == "none":
        return (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    raise ValueError(f"Chế độ chuẩn hóa ảnh không hợp lệ: {mode!r} (dataset|imagenet|none)")


def audio_normalization(stats: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Mean/std theo từng mel bin (64 giá trị), fit chỉ từ audio_train train gốc."""
    block = stats["audio_normalization"]
    mean = [float(v) for v in block["mean_per_bin"]]
    std = [float(v) for v in block["std_per_bin"]]
    if len(mean) != 64 or len(std) != 64:
        raise ValueError("audio_normalization trong preprocess_stats.json phải có 64 bin.")
    return mean, std


def index_path(dataset: str, processed_dir: Path = PROCESSED_DIR) -> Path:
    if dataset not in DATASET_SPLITS:
        raise ValueError(f"Dataset không hợp lệ: {dataset!r}. Chọn một trong {sorted(DATASET_SPLITS)}")
    return processed_dir / f"{dataset}_index.csv"


__all__ = [
    "DATASET_SPLITS",
    "EMOTIONS",
    "LABEL_TO_INDEX",
    "ROOT",
    "STATS_PATH",
    "audio_normalization",
    "image_normalization",
    "index_path",
    "load_preprocess_stats",
]
