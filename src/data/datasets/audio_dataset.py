"""AudioDataset: đọc WAV đã tiền xử lý và trích log-mel làm đầu vào model âm thanh.

Mỗi mẫu trả về (tensor log-mel float32 shape (1, 64, 188), nhãn int64).
Log-mel dùng đúng hàm đã dùng khi tiền xử lý (64 bin, n_fft=1024, hop=256).
Chuẩn hóa theo từng bin bằng mean/std fit **chỉ từ audio_train train gốc**
ghi trong preprocess_stats.json, tránh leakage từ validation/test.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from ..preprocess.audio_preprocess import log_mel
from ..common import ROOT
from .config import DATASET_SPLITS, audio_normalization, load_preprocess_stats
from ..preprocess.config import AUDIO_N_SAMPLES, AUDIO_SAMPLE_RATE, LABEL_TO_INDEX, PROCESSED_DIR


class AudioDataset(Dataset):
    def __init__(
        self,
        dataset_name: str = "audio_train",
        split: str = "train",
        processed_dir: Path = PROCESSED_DIR,
        stats: dict[str, Any] | None = None,
        normalize: bool = True,
        normalization: str = "dataset",
        augment: bool = False,
        spec_augment: bool = False,
        domain_augment: bool = True,
        original_only: bool = False,
        domain_level: str = "strong",
    ) -> None:
        if dataset_name not in DATASET_SPLITS:
            raise ValueError(f"Dataset không hợp lệ: {dataset_name!r}")
        modality, splits = DATASET_SPLITS[dataset_name]
        if modality != "audio":
            raise ValueError(f"{dataset_name} không phải dataset âm thanh.")
        if split not in splits:
            raise ValueError(f"{dataset_name} không có split {split!r}; hợp lệ: {splits}")

        self.dataset_name = dataset_name
        self.split = split
        self.processed_dir = Path(processed_dir)
        self.normalize = normalize
        if normalization not in ("dataset", "cmvn", "mean_only", "cmvn_mean"):
            raise ValueError(f"Chế độ chuẩn hóa audio không hợp lệ: {normalization!r} (dataset|cmvn|mean_only|cmvn_mean)")
        # cmvn_mean va mean_only la cung mot che do: chi tru trung binh theo
        # tung file, giu nguyen do bien thien nang luong. Notebook dung ten
        # cmvn_mean, code cu dung mean_only nen chap nhan ca hai.
        if normalization == "cmvn_mean":
            normalization = "mean_only"
        self.normalization_mode = normalization
        self.augment = bool(augment and split == "train")
        self.spec_augment = bool(spec_augment and split == "train")
        if domain_level not in ("strong", "light"):
            raise ValueError(f"domain_level không hợp lệ: {domain_level!r} (strong|light)")
        self.domain_level = str(domain_level)
        self.domain_augment = bool(domain_augment and augment and split == "train")
        self.stats = stats if stats is not None else load_preprocess_stats(self.processed_dir / "preprocess_stats.json")
        mean, std = audio_normalization(self.stats)
        self.mel_mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1)
        self.mel_std = np.asarray(std, dtype=np.float32).reshape(-1, 1)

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
            raise FileNotFoundError(f"Thiếu {len(missing)} file WAV, ví dụ: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.records)

    @property
    def label_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(r["label"] for r in self.records).items()))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        path = ROOT / record["output_path"]
        waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        if sample_rate != AUDIO_SAMPLE_RATE:
            raise ValueError(f"{path} có sample rate {sample_rate}, kỳ vọng {AUDIO_SAMPLE_RATE}.")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if len(waveform) != AUDIO_N_SAMPLES:
            raise ValueError(f"{path} có {len(waveform)} mẫu, kỳ vọng {AUDIO_N_SAMPLES}.")
        waveform = waveform.astype(np.float32)
        if self.domain_augment:
            # Domain randomization là tập siêu của augmentation thường (gồm
            # speed perturbation, nhiễu nền, band-pass, tilt phổ, reverb...),
            # nên chỉ áp dụng phép biến đổi mạnh này khi train.
            from ..preprocess.augmentations import augment_waveform_domain

            rng = random.Random(random.randrange(1 << 63))
            waveform = augment_waveform_domain(waveform, AUDIO_SAMPLE_RATE, rng, level=self.domain_level)
        elif self.augment:
            from ..preprocess.augmentations import augment_waveform

            rng = random.Random(random.randrange(1 << 63))
            waveform = augment_waveform(waveform, AUDIO_SAMPLE_RATE, rng)
        mel = log_mel(waveform)
        if self.normalize:
            if self.normalization_mode == "cmvn":
                # Chuẩn hóa theo từng utterance: trừ trung bình và chia độ lệch
                # chuẩn của chính file đó theo từng mel bin (nhỏ hơn 1e-5 bị chặn).
                # Cách này khử phần lớn khác biệt kênh ghi/người nói giữa
                # RAVDESS và TESS, thay vì dùng thống kê nặng mùi RAVDESS.
                mean_t = mel.mean(axis=1, keepdims=True)
                std_t = np.maximum(mel.std(axis=1, keepdims=True), 1e-5)
                mel = ((mel - mean_t) / std_t).astype(np.float32)
            elif self.normalization_mode == "mean_only":
                # Chi tru trung binh pho theo tung file, GIU nguyen do bien
                # thien nang luong theo thoi gian: khac CMVN (chia theo std
                # cua chinh file, bop tin hieu happy/sad) va khac dataset
                # (tru ca mean toan tap, chet vi khac nguoi noi/micro).
                # Van chia cho std theo bin cua tap train de dua thang do
                # log-mel (do lech chuan theo thoi gian co the ~39) ve
                # khoang hoat dong binh thuong cho VGG; day la hang so co
                # dinh theo bin nen khong xoa khac biet nang luong giua
                # cac utterance nhu CMVN.
                mel = ((mel - mel.mean(axis=1, keepdims=True)) / self.mel_std).astype(np.float32)
            else:
                mel = (mel - self.mel_mean) / self.mel_std
        if self.spec_augment:
            from ..preprocess.augmentations import spec_augment

            rng = random.Random(random.randrange(1 << 63))
            mel = spec_augment(mel, rng)
        tensor = torch.from_numpy(np.ascontiguousarray(mel, dtype=np.float32)).unsqueeze(0)
        label = torch.tensor(LABEL_TO_INDEX[record["label"]], dtype=torch.long)
        return tensor, label
