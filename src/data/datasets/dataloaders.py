"""Factory tạo DataLoader cho Bước 4 từ data/processed.

Quy tắc chống leakage/shuffle:
- Chỉ split ``train`` mới shuffle.
- ``validation`` và ``test`` luôn giữ thứ tự, không shuffle.
- Không dùng balanced sampler/class weight vì Train đã cân bằng vật lý trên đĩa.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .audio_dataset import AudioDataset
from .config import load_preprocess_stats
from .face_dataset import FaceDataset
from ..preprocess.config import PROCESSED_DIR


def _worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    torch.manual_seed(seed)


def face_loader(
    dataset_name: str = "face_train",
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 0,
    normalization: str = "dataset",
    processed_dir: Path = PROCESSED_DIR,
    stats: dict[str, Any] | None = None,
    seed: int = 42,
    augment: bool = False,
) -> DataLoader:
    dataset = FaceDataset(dataset_name, split, processed_dir, normalization, stats=stats, augment=augment)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=False,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )


def audio_loader(
    dataset_name: str = "audio_train",
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 0,
    processed_dir: Path = PROCESSED_DIR,
    stats: dict[str, Any] | None = None,
    seed: int = 42,
    augment: bool = False,
    spec_augment: bool = False,
) -> DataLoader:
    dataset = AudioDataset(dataset_name, split, processed_dir, stats=stats, augment=augment, spec_augment=spec_augment)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=False,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        generator=generator,
    )


def load_all_loaders(
    face_batch_size: int = 32,
    audio_batch_size: int = 32,
    num_workers: int = 0,
    normalization: str = "dataset",
    processed_dir: Path = PROCESSED_DIR,
    seed: int = 42,
    augment_train: bool = False,
    spec_augment_train: bool = False,
) -> dict[str, DataLoader]:
    """Tạo đủ 6 loader: face/audio × train/validation/test."""
    stats = load_preprocess_stats(processed_dir / "preprocess_stats.json")
    loaders: dict[str, DataLoader] = {}
    for key, batch in [
        ("face_train", face_batch_size),
        ("face_validation", face_batch_size),
        ("face_test", face_batch_size),
        ("audio_train", audio_batch_size),
        ("audio_validation", audio_batch_size),
        ("audio_test", audio_batch_size),
    ]:
        mapping = {
            "face_train": ("face_train", "train", face_loader),
            "face_validation": ("face_train", "validation", face_loader),
            "face_test": ("face_test", "test", face_loader),
            "audio_train": ("audio_train", "train", audio_loader),
            "audio_validation": ("audio_train", "validation", audio_loader),
            "audio_test": ("audio_test", "test", audio_loader),
        }
        dataset_name, split_name, fn = mapping[key]
        loaders[key] = fn(
            dataset_name=dataset_name,
            split=split_name,
            batch_size=batch,
            num_workers=num_workers,
            processed_dir=processed_dir,
            stats=stats,
            seed=seed,
            **({"normalization": normalization} if fn is face_loader else {}),
            **({"augment": augment_train} if split_name == "train" else {}),
            **({"spec_augment": spec_augment_train} if fn is audio_loader and split_name == "train" else {}),
        )
    return loaders
