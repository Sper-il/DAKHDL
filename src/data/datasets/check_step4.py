"""Kiểm tra Bước 4: in kích thước dataset, phân bố nhãn và shape của batch mẫu.

Chạy: python -m src.data.datasets.check_step4 [--batch-size 8] [--face-normalization dataset|imagenet|none]
"""

from __future__ import annotations

import argparse

import torch

from .dataloaders import audio_loader, face_loader


def describe(name: str, loader) -> None:
    ds = loader.dataset
    x, y = next(iter(loader))
    print(f"\n{name}: dataset={ds.dataset_name} split={ds.split} len={len(ds)}")
    print(f"  label_counts={ds.label_counts}")
    print(f"  batch: X{tuple(x.shape)} {x.dtype}, y{tuple(y.shape)} {y.dtype} labels={y.tolist()}")
    print(f"  sampler={type(loader.sampler).__name__} batch_size={loader.batch_size} num_workers={loader.num_workers}")
    assert x.shape[0] == len(y)
    if name.startswith("face"):
        assert x.ndim == 4 and x.shape[1:] == (3, 224, 224), x.shape
    else:
        assert x.ndim == 4 and x.shape[1] == 1 and x.shape[2] == 64, x.shape


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra Dataset/DataLoader Bước 4.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--face-normalization", choices=["dataset", "imagenet", "none"], default="dataset")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(42)
    describe("face_train/train", face_loader("face_train", "train", args.batch_size, args.num_workers, args.face_normalization))
    describe("face_train/validation", face_loader("face_train", "validation", args.batch_size, args.num_workers, args.face_normalization))
    describe("face_test/test", face_loader("face_test", "test", args.batch_size, args.num_workers, args.face_normalization))
    describe("audio_train/train", audio_loader("audio_train", "train", args.batch_size, args.num_workers))
    describe("audio_train/validation", audio_loader("audio_train", "validation", args.batch_size, args.num_workers))
    describe("audio_test/test", audio_loader("audio_test", "test", args.batch_size, args.num_workers))
    print("\nBước 4 đạt: cả 6 loader đều trả batch đúng shape và nhãn hợp lệ.")


if __name__ == "__main__":
    main()
