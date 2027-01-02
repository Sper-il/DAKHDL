"""Factory tạo DataLoader cho Bước 4 từ data/processed.

Quy tắc chống leakage/shuffle:
- Chỉ split ``train`` mới shuffle.
- ``validation`` và ``test`` luôn giữ thứ tự, không shuffle.
- Cân bằng lớp được thực hiện bằng sampler trong lúc train (xem
  ``CappedBalancedSampler``) trên dữ liệu gốc, thay cho cân bằng vật lý bằng
  nhân bản bản augment trên đĩa: mỗi ảnh gốc lặp tối đa ``max_repeat`` lần/epoch.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .audio_dataset import AudioDataset
from .config import load_preprocess_stats
from .face_dataset import FaceDataset
from ..preprocess.config import PROCESSED_DIR


def _worker_init_fn(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2**32)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class CappedBalancedSampler(Sampler[int]):
    """Sampler cân bằng lớp có giới hạn số lần lặp của mỗi mẫu gốc mỗi epoch.

    Thuật toán:
    - Đếm số mẫu gốc theo lớp.
    - Mục tiêu mỗi lớp = min(max_count, max_repeat * count_lớp) với max_count
      là số mẫu của lớp lớn nhất. Như vậy lớp hiếm không bị lặp vượt quá
      ``max_repeat`` lần/epoch, còn lớp phổ biến giữ nguyên tần suất tự nhiên.
    - Trọng số mỗi mẫu = mục tiêu_lớp / (7 * count_lớp).
    - Tổng số mẫu mỗi epoch = tổng các mục tiêu lớp.

    Ví dụ mặt (max_repeat=4): disgust 178 gốc -> mục tiêu 712 (không phải 5000),
    lớp lớn nhất neutral 10161 giữ nguyên. Audio neutral 76 -> 152 khi max_repeat>=2.

    Attributes:
        weights: tensor trọng số theo từng vị trí mẫu (để tương thích ngược).
        num_samples: tổng số mẫu rút ra mỗi epoch.
        class_targets: dict nhãn -> mục tiêu mẫu/epoch.
    """

    def __init__(
        self,
        labels: list[str],
        max_repeat: int = 4,
        seed: int = 42,
        replacement: bool = False,
        class_max_repeat: dict[str, int] | None = None,
    ) -> None:
        if max_repeat < 1:
            raise ValueError(f"max_repeat phải >= 1, nhận {max_repeat}")
        if not labels:
            raise ValueError("CappedBalancedSampler cần ít nhất một mẫu.")
        self.labels = list(labels)
        self.max_repeat = int(max_repeat)
        self.seed = int(seed)
        self.replacement = bool(replacement)
        self._epoch = 0

        counts = Counter(self.labels)
        self.class_counts = dict(sorted(counts.items()))
        max_count = max(counts.values())
        num_classes = len(counts)
        overrides = {str(k): int(v) for k, v in (class_max_repeat or {}).items()}
        if any(v < 1 for v in overrides.values()):
            raise ValueError(f"class_max_repeat phải >= 1, nhận {overrides}")
        self.class_max_repeat = overrides
        self.class_targets: dict[str, int] = {
            label: int(min(max_count, overrides.get(label, self.max_repeat) * c))
            for label, c in counts.items()
        }
        self.num_samples = int(sum(self.class_targets.values()))

        class_weight = {
            label: self.class_targets[label] / (num_classes * counts[label])
            for label in counts
        }
        self.weights = torch.tensor(
            [class_weight[lb] for lb in self.labels], dtype=torch.double
        )

        # Danh sách vị trí mẫu theo lớp, để rút mẫu có kiểm soát số lần lặp.
        self._by_label: dict[str, list[int]] = defaultdict(list)
        for idx, lb in enumerate(self.labels):
            self._by_label[lb].append(idx)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self):
        # Mỗi epoch dùng seed khác nhau để tập hợp mẫu lặp khác nhau, nhưng vẫn
        # tái lập được khi đặt lại seed ban đầu.
        g = torch.Generator().manual_seed(self.seed + self._epoch)
        self._epoch += 1
        indices: list[int] = []
        for label in sorted(self._by_label):
            pool = self._by_label[label]
            target = self.class_targets[label]
            if self.replacement:
                # Rút có hoàn lại theo trọng số đồng đều trong lớp (trọng số lớp
                # đã được đưa vào qua target), dùng generator của sampler.
                drawn = torch.randint(
                    low=0, high=len(pool), size=(target,), generator=g
                ).tolist()
                indices.extend(pool[i] for i in drawn)
            else:
                # Không hoàn lại: lặp lại các vòng xáo trộn cho đến khi đủ target.
                remaining = target
                while remaining > 0:
                    perm = torch.randperm(len(pool), generator=g).tolist()
                    take = perm[:remaining]
                    indices.extend(pool[i] for i in take)
                    remaining -= len(take)
        # Xáo trộn toàn cục để các lớp không xếp thành khối theo batch.
        order = torch.randperm(len(indices), generator=g).tolist()
        return iter([indices[i] for i in order])


def _records_labels(dataset) -> list[str]:
    records = getattr(dataset, "records", None)
    if records is None:
        raise ValueError("Dataset không có thuộc tính records để tạo sampler cân bằng.")
    return [r["label"] for r in records]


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
    original_only: bool = False,
    balanced_sampler: bool = False,
    max_repeat: int = 4,
    grayscale: bool = False,
    augment_profile: str = "strong",
    class_max_repeat: dict[str, int] | None = None,
) -> DataLoader:
    dataset = FaceDataset(
        dataset_name, split, processed_dir, normalization,
        stats=stats, augment=augment, original_only=original_only,
        grayscale=grayscale, augment_profile=augment_profile,
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    shuffle = split == "train"
    if balanced_sampler and split == "train":
        sampler = CappedBalancedSampler(
            _records_labels(dataset), max_repeat=max_repeat, seed=seed,
            class_max_repeat=class_max_repeat,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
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
    normalization: str = "dataset",
    domain_augment: bool = True,
    original_only: bool = False,
    balanced_sampler: bool = False,
    max_repeat: int = 4,
    domain_level: str = "strong",
    class_max_repeat: dict[str, int] | None = None,
) -> DataLoader:
    dataset = AudioDataset(
        dataset_name, split, processed_dir, stats=stats,
        normalization=normalization, augment=augment,
        spec_augment=spec_augment, domain_augment=domain_augment,
        original_only=original_only, domain_level=domain_level,
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    shuffle = split == "train"
    if balanced_sampler and split == "train":
        sampler = CappedBalancedSampler(
            _records_labels(dataset), max_repeat=max_repeat, seed=seed,
            class_max_repeat=class_max_repeat,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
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
    audio_normalization: str = "dataset",
    domain_augment_train: bool = True,
    original_only: bool = False,
    balanced_sampler: bool = False,
    max_repeat: int = 4,
    grayscale: bool = False,
    face_augment_profile: str = "strong",
    domain_level: str = "strong",
    class_max_repeat: dict[str, int] | None = None,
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
        is_train = split_name == "train"
        # Validation/test luôn chỉ dùng ảnh/file gốc để đo trung thực, không phụ
        # thuộc cờ original_only của train.
        orig_only = original_only if is_train else True
        if fn is face_loader:
            loaders[key] = fn(
                dataset_name=dataset_name, split=split_name,
                batch_size=batch, num_workers=num_workers,
                normalization=normalization, processed_dir=processed_dir,
                stats=stats, seed=seed,
                augment=augment_train if is_train else False,
                original_only=orig_only,
                balanced_sampler=balanced_sampler if is_train else False,
                max_repeat=max_repeat,
                grayscale=grayscale,
                augment_profile=face_augment_profile,
                class_max_repeat=class_max_repeat,
            )
        else:
            loaders[key] = fn(
                dataset_name=dataset_name, split=split_name,
                batch_size=batch, num_workers=num_workers,
                processed_dir=processed_dir, stats=stats, seed=seed,
                augment=augment_train if is_train else False,
                spec_augment=spec_augment_train if is_train else False,
                normalization=audio_normalization,
                domain_augment=domain_augment_train if is_train else False,
                original_only=orig_only,
                balanced_sampler=balanced_sampler if is_train else False,
                max_repeat=max_repeat,
                domain_level=domain_level,
                class_max_repeat=class_max_repeat,
            )
    return loaders
