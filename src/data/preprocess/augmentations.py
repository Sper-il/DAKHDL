"""Augmentation dùng khi cân bằng vật lý Train lúc tiền xử lý.

Chỉ chứa hai hàm còn được pipeline hiện tại dùng:
- ``augment_waveform``: biến thể sóng âm cho audio_train Train.
- ``augment_image``: biến thể ảnh cho face_train Train.
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def augment_image(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    angle = rng.uniform(-12, 12)
    scale = rng.uniform(0.92, 1.08)
    tx = rng.uniform(-0.06, 0.06) * w
    ty = rng.uniform(-0.06, 0.06) * h
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 2] += tx
    m[1, 2] += ty
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = rng.uniform(0.85, 1.15)   # tương phản
    beta = rng.uniform(-12, 12)       # độ sáng
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.25:
        noise = rng.gauss(0, 1)  # placeholder số học cho seed ổn định
        noise_arr = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4.0, out.shape)
        out = np.clip(out.astype(np.float32) + noise_arr, 0, 255).astype(np.uint8)
    if rng.random() < 0.20:
        ew, eh = rng.randint(w // 12, w // 6), rng.randint(h // 12, h // 6)
        ex, ey = rng.randint(0, max(0, w - ew - 1)), rng.randint(0, max(0, h - eh - 1))
        out[ey:ey + eh, ex:ex + ew] = int(0.5 * (out[ey:ey + eh, ex:ex + ew].mean(axis=(0, 1, 2)) if out.ndim == 3 else out[ey:ey + eh, ex:ex + ew].mean()))
    return np.ascontiguousarray(out)


def augment_waveform(y: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    out = y.astype(np.float32).copy()
    gain_db = rng.uniform(-4.0, 4.0)
    out *= 10 ** (gain_db / 20.0)
    shift = rng.randint(-1600, 1600)
    if shift > 0:
        out = np.concatenate([np.zeros(shift, dtype=np.float32), out])[: len(y)]
    elif shift < 0:
        out = np.concatenate([out[-shift:], np.zeros(-shift, dtype=np.float32)])
    if rng.random() < 0.5:
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) if len(out) else 0.0
        if rms > 0:
            snr_db = rng.uniform(25.0, 35.0)
            noise_std = rms / (10 ** (snr_db / 20.0))
            noise_rng = np.random.default_rng(rng.randrange(1 << 30))
            out += noise_rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    if rng.random() < 0.4:
        seg = rng.randint(int(0.05 * sr), int(0.25 * sr))
        start = rng.randint(0, max(0, len(out) - seg))
        out[start:start + seg] = 0.0
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    cap = 10 ** (-1.0 / 20.0)
    if peak > cap:
        out *= cap / peak
    return out.astype(np.float32)
