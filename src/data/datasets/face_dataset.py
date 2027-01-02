"""FaceDataset: đọc PNG đã tiền xử lý trong data/processed thành tensor ảnh.

Nguồn dữ liệu là các file *_index.csv (đã kiểm chứng truy vết về data/raw).
Mỗi mẫu trả về (tensor ảnh float32 shape (3, 224, 224), nhãn int64).
Chuẩn hóa mặc định dùng mean/std của face_train train trong preprocess_stats.json;
có thể đổi sang 'imagenet' khi dùng backbone pretrained ở các bước sau.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ..common import ROOT
from .config import DATASET_SPLITS, image_normalization, load_preprocess_stats
from ..preprocess.config import LABEL_TO_INDEX, PROCESSED_DIR


class FaceDataset(Dataset):
    def __init__(
        self,
        dataset_name: str = "face_train",
        split: str = "train",
        processed_dir: Path = PROCESSED_DIR,
        normalization: str = "dataset",
        transform: Callable | None = None,
        stats: dict[str, Any] | None = None,
        augment: bool = False,
        original_only: bool = False,
        grayscale: bool = False,
        augment_profile: str = "strong",
    ) -> None:
        if dataset_name not in DATASET_SPLITS:
            raise ValueError(f"Dataset không hợp lệ: {dataset_name!r}")
        modality, splits = DATASET_SPLITS[dataset_name]
        if modality != "image":
            raise ValueError(f"{dataset_name} không phải dataset ảnh.")
        if split not in splits:
            raise ValueError(f"{dataset_name} không có split {split!r}; hợp lệ: {splits}")

        self.dataset_name = dataset_name
        self.split = split
        self.processed_dir = Path(processed_dir)
        self.transform = transform
        if augment_profile not in ("strong", "moderate"):
            raise ValueError(f"augment_profile không hợp lệ: {augment_profile!r} (strong|moderate)")
        self.grayscale = bool(grayscale)
        self.augment_profile = str(augment_profile)
        self.augment = bool(augment and split == "train")
        self.stats = stats if stats is not None else load_preprocess_stats(self.processed_dir / "preprocess_stats.json")
        mean, std = image_normalization(self.stats, normalization)
        self.normalization_mode = normalization
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        index_file = self.processed_dir / f"{dataset_name}_index.csv"
        with index_file.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.original_only = bool(original_only)
        self.records = [
            r for r in rows
            if r["split"] == split
            and r.get("status", "ok") == "ok"
            and (not original_only or r.get("kind") == "original")
        ]
        if not self.records:
            raise ValueError(f"Không có mẫu hợp lệ cho {dataset_name}/{split} trong {index_file}")
        missing = [r["output_path"] for r in self.records if not (ROOT / r["output_path"]).exists()]
        if missing:
            raise FileNotFoundError(f"Thiếu {len(missing)} file ảnh, ví dụ: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.records)

    @property
    def label_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(r["label"] for r in self.records).items()))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        path = ROOT / record["output_path"]
        with Image.open(path) as img:
            image = img.convert("L" if self.grayscale else "RGB")
            if self.transform is not None:
                image = self.transform(image)
            if self.augment:
                from ..preprocess.augmentations import augment_image

                rng = random.Random(random.randrange(1 << 63))
                arr = augment_image(
                    np.asarray(image.convert("RGB") if self.grayscale else image),
                    rng, profile=self.augment_profile,
                )
                image = Image.fromarray(arr)
            elif self.grayscale:
                arr = np.asarray(image)
                image = Image.fromarray(np.stack([arr, arr, arr], axis=-1))
            tensor = self.to_tensor(image)
        label = torch.tensor(LABEL_TO_INDEX[record["label"]], dtype=torch.long)
        return tensor, label
