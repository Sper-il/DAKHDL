"""Tiền xử lý âm thanh (đặc tả 3.5): mono 16 kHz, trim biên, chuẩn hóa RMS, log-mel.

Quy trình cho từng file (không có tham số fit theo dataset, trừ thống kê
chuẩn hóa log-mel tính trên train split và ghi trong stats.json):
1. Đọc bằng container thật (soundfile, xử lý cả AIFF mang đuôi .wav), downmix mono.
2. Resample về 16 kHz bằng scipy.signal.resample_poly với tỷ lệ rút gọn theo ước chung
   lớn nhất (48 kHz -> 1/3, 24.414 Hz -> 8000/12207, 96 kHz -> 1/6).
3. Trim khoảng lặng đầu/cuối theo RMS khung 20 ms dưới -40 dBFS, giữ đệm 100 ms.
4. Chuẩn hóa RMS về -20 dBFS, khống chế peak ở -1 dBFS để tránh clipping.
5. Center-crop / zero-pad đối xứng về đúng 3,0 giây (48.000 mẫu).
Đầu ra: WAV PCM-16 mono 16 kHz và log-mel float32 (64 x 188) lưu .npy cạnh file WAV.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .common import label_index, raw_path
from .config import (
    AUDIO_N_SAMPLES,
    AUDIO_SAMPLE_RATE,
    AUDIO_SECONDS,
    MEL_FMAX,
    MEL_FMIN,
    MEL_HOP_LENGTH,
    MEL_N_FFT,
    MEL_N_MELS,
    PEAK_CAP_DBFS,
    TARGET_RMS_DBFS,
    TRIM_FRAME_MS,
    TRIM_PAD_MS,
    TRIM_THRESHOLD_DBFS,
)


def resample_to_16k(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == AUDIO_SAMPLE_RATE:
        return y.astype(np.float32)
    g = math.gcd(sr, AUDIO_SAMPLE_RATE)
    up, down = AUDIO_SAMPLE_RATE // g, sr // g
    z = resample_poly(y.astype(np.float64), up, down)
    return z.astype(np.float32)


def trim_silence_edges(y: np.ndarray, sr: int) -> tuple[np.ndarray, dict[str, Any]]:
    frame = max(1, int(round(sr * TRIM_FRAME_MS / 1000)))
    pad = int(round(sr * TRIM_PAD_MS / 1000))
    n_frames = len(y) // frame
    if n_frames == 0:
        return y, {"trimmed": False, "orig_samples": int(len(y))}
    trimmed = y[: n_frames * frame].reshape(n_frames, frame)
    dbfs = 20 * np.log10(np.maximum(np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1)), 1e-12))
    active = np.flatnonzero(dbfs >= TRIM_THRESHOLD_DBFS)
    if len(active) == 0:
        return y, {"trimmed": False, "orig_samples": int(len(y)), "all_silent": True}
    start = max(0, int(active[0]) * frame - pad)
    end = min(len(y), (int(active[-1]) + 1) * frame + pad)
    return y[start:end], {"trimmed": True, "orig_samples": int(len(y)), "trim_start": start, "trim_end": end}


def normalize_loudness(y: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if len(y) else 0.0
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    info = {"rms_before_dbfs": round(20 * math.log10(max(rms, 1e-12)), 3), "peak_before": round(peak, 6)}
    if rms > 0:
        gain = (10 ** (TARGET_RMS_DBFS / 20.0)) / rms
        y = (y * gain).astype(np.float32)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
    cap = 10 ** (PEAK_CAP_DBFS / 20.0)
    if peak > cap:
        y = (y * (cap / peak)).astype(np.float32)
    info["peak_after"] = round(float(np.max(np.abs(y))) if len(y) else 0.0, 6)
    info["rms_after_dbfs"] = round(20 * math.log10(max(float(np.sqrt(np.mean(y.astype(np.float64) ** 2))), 1e-12)), 3) if len(y) else 0.0
    return y, info


def fix_duration(y: np.ndarray, n: int = AUDIO_N_SAMPLES) -> np.ndarray:
    if len(y) > n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    if len(y) < n:
        left = (n - len(y)) // 2
        right = n - len(y) - left
        return np.pad(y, (left, right)).astype(np.float32)
    return y.astype(np.float32)


def log_mel(y: np.ndarray) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y, sr=AUDIO_SAMPLE_RATE, n_fft=MEL_N_FFT, hop_length=MEL_HOP_LENGTH,
        n_mels=MEL_N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX, center=True,
    )
    logmel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    return logmel.astype(np.float32)


def preprocess_audio_array(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    info: dict[str, Any] = {"orig_sample_rate": int(sr), "orig_channels": int(1 if np.ndim(y) == 1 else 0)}
    z = resample_to_16k(y, sr)
    z, trim_info = trim_silence_edges(z, AUDIO_SAMPLE_RATE)
    info.update(trim_info)
    z, loud_info = normalize_loudness(z)
    info.update(loud_info)
    z = fix_duration(z)
    mel = log_mel(z)
    info["mel_shape"] = "x".join(str(v) for v in mel.shape)
    info["mel_sum"] = round(float(mel.astype(np.float64).sum()), 4)
    info["mel_sumsq"] = round(float((mel.astype(np.float64) ** 2).sum()), 4)
    info["mel_count"] = int(mel.size)
    # Per-bin sums for train-split normalization statistics (aggregated by caller).
    info["mel_bin_sum"] = [round(float(v), 4) for v in mel.astype(np.float64).sum(axis=1)]
    info["mel_bin_sumsq"] = [round(float(v), 4) for v in (mel.astype(np.float64) ** 2).sum(axis=1)]
    info["mel_bin_count"] = int(mel.shape[1])
    return z, mel, info


def process_one_audio(args: tuple[str, str, str, str, str]) -> dict[str, Any]:
    """Xử lý 1 file âm thanh theo manifest. args = (dataset, split, label, rel, out_wav_rel)."""
    dataset, split, label, rel, out_rel = args
    src = raw_path(dataset, rel)
    dst = Path(out_rel)
    mel_path = dst.with_suffix(".npy")
    row: dict[str, Any] = {
        "dataset": dataset, "split": split, "label": label, "label_index": label_index(label),
        "source_path": rel, "output_path": dst.as_posix(), "mel_path": mel_path.as_posix(),
        "status": "ok", "error": "", "orig_sample_rate": "", "orig_channels": "",
        "duration_after_sec": round(AUDIO_SECONDS, 3), "mel_shape": "",
        "mel_sum": 0.0, "mel_sumsq": 0.0, "mel_count": 0,
        "mel_bin_sum": "", "mel_bin_sumsq": "", "mel_bin_count": 0,
    }
    try:
        y, sr = sf.read(str(src), dtype="float32", always_2d=False)
        orig_channels = 2 if y.ndim > 1 else 1
        fixed, mel, info = preprocess_audio_array(y, sr)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), fixed, AUDIO_SAMPLE_RATE, subtype="PCM_16")
        np.save(str(mel_path), mel)
        row.update({
            "orig_sample_rate": int(sr), "orig_channels": orig_channels,
            "mel_shape": info["mel_shape"],
            "mel_sum": info["mel_sum"], "mel_sumsq": info["mel_sumsq"], "mel_count": info["mel_count"],
            "mel_bin_sum": ";".join(str(v) for v in info["mel_bin_sum"]),
            "mel_bin_sumsq": ";".join(str(v) for v in info["mel_bin_sumsq"]),
            "mel_bin_count": info["mel_bin_count"],
        })
    except Exception as exc:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row
