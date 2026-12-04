"""Transform cho nhánh tiếng: SpecAugment online (chi dung cho train)."""
from __future__ import annotations
import random
import torch


class SpecAugment:
    """SpecAugment online tren mel [1, F, T].

    Che 1 dai bang tan + 1 dai thoi gian ngau nhien. Chi ap dung khi train;
    val/test dung transform None de giữ nguyen mel goc.
    """

    def __init__(self, time_mask: int = 20, freq_mask: int = 16,
                 n_time: int = 1, n_freq: int = 1, p: float = 0.5):
        self.time_mask = time_mask
        self.freq_mask = freq_mask
        self.n_time = n_time
        self.n_freq = n_freq
        self.p = p

    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return mel
        out = mel.clone()
        _, f, t = out.shape
        for _ in range(self.n_time):
            tm = random.randint(0, self.time_mask)
            if tm == 0:
                continue
            t0 = random.randint(0, max(0, t - tm))
            out[:, :, t0:t0 + tm] = out.mean()
        for _ in range(self.n_freq):
            fm = random.randint(0, self.freq_mask)
            if fm == 0:
                continue
            f0 = random.randint(0, max(0, f - fm))
            out[:, f0:f0 + fm, :] = out.mean()
        return out


def build_train_audio_transform():
    """Transform cho tap train nhanh tieng (SpecAugment)."""
    return SpecAugment()
