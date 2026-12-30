"""Trích xuất đặc trưng và thống kê Audio EDA (mục 2.1 – 2.10)."""

from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import stft

from ..common import (
    AUDIO_EXTS,
    AUDIO_NOISE_FLOOR_DBFS,
    AUDIO_NOISE_FRAME_RATIO,
    CLIP_THRESHOLD,
    EMOTIONS,
    HIGH_VOLUME_DBFS,
    LOW_VOLUME_DBFS,
    SILENCE_DBFS,
    duplicate_groups,
    label_stats,
    list_files,
    quantiles,
    safe_mean,
    sha256_file,
)

_BIT_MAP = {
    "PCM_8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
    "FLOAT": 32, "DOUBLE": 64,
}
_MEL_FB: dict[tuple[int, int, int], np.ndarray] = {}


def get_mel_fb(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    import librosa

    key = (sr, n_fft, n_mels)
    if key not in _MEL_FB:
        _MEL_FB[key] = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels).astype("float32")
    return _MEL_FB[key]


def analyze_one_audio(args: tuple[str, str, str]) -> dict[str, Any]:
    """Trích xuất toàn bộ chỉ số của 1 file audio. Chạy trong tiến trình con."""
    dataset, rel, abs_path = args
    path = Path(abs_path)
    rec: dict[str, Any] = {
        "dataset": dataset,
        "path": rel,
        "label": path.parent.name,
        "ext": path.suffix.lower(),
        "readable": False,
        "error": None,
        "sha256": None,
    }
    try:
        rec["sha256"] = sha256_file(path)
        info = sf.info(str(path))
        rec["bytes"] = int(path.stat().st_size)
        rec["format"] = info.format
        rec["subtype"] = info.subtype
        rec["sample_rate"] = int(info.samplerate)
        rec["channels"] = int(info.channels)
        rec["bit_depth"] = _BIT_MAP.get(info.subtype)

        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
        rec["readable"] = True
        rec["frames"] = int(y.shape[0])
        y = y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]
        rec["duration"] = round(len(y) / sr, 4)

        # 2.5 Nhiễu / méo / âm lượng
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        rms = float(np.sqrt(np.mean(y.astype("float64") ** 2))) if len(y) else 0.0
        rec["peak"] = round(peak, 6)
        rec["rms"] = round(rms, 6)
        rec["rms_dbfs"] = round(20 * math.log10(max(rms, 1e-12)), 3)
        rec["peak_dbfs"] = round(20 * math.log10(max(peak, 1e-12)), 3)
        rec["clipped_sample_ratio"] = round(float(np.mean(np.abs(y) >= CLIP_THRESHOLD)), 6)
        rec["clipping"] = bool(rec["clipped_sample_ratio"] > 0.001)
        rec["too_quiet"] = bool(rec["rms_dbfs"] < LOW_VOLUME_DBFS)
        rec["too_loud"] = bool(rec["rms_dbfs"] > HIGH_VOLUME_DBFS)

        # 2.6 Khoảng lặng & nền nhiễu theo khung 20 ms
        win = max(int(0.02 * sr), 16)
        n_frames = len(y) // win
        if n_frames > 0:
            frames = y[: n_frames * win].reshape(n_frames, win)
            frame_rms = np.sqrt(np.mean(frames.astype("float64") ** 2, axis=1))
            frame_db = 20 * np.log10(np.maximum(frame_rms, 1e-12))
            silent = frame_db < SILENCE_DBFS
            rec["silence_ratio"] = round(float(np.mean(silent)), 4)
            max_run = 0
            run = 0
            for flag in silent:
                run = run + 1 if flag else 0
                max_run = max(max_run, run)
            rec["longest_silence_sec"] = round(max_run * win / sr, 4)
            rec["high_silence"] = bool(rec["silence_ratio"] > 0.5)
            n_low = max(1, int(round(AUDIO_NOISE_FRAME_RATIO * n_frames)))
            noise_floor = float(np.mean(np.sort(frame_db)[:n_low]))
            rec["noise_floor_dbfs"] = round(noise_floor, 3)
            rec["noisy"] = bool(noise_floor > AUDIO_NOISE_FLOOR_DBFS)
        else:
            rec["silence_ratio"] = 1.0
            rec["longest_silence_sec"] = rec["duration"]
            rec["high_silence"] = True
            rec["noise_floor_dbfs"] = rec["rms_dbfs"]
            rec["noisy"] = bool(rec["rms_dbfs"] > AUDIO_NOISE_FLOOR_DBFS)

        # 2.7 STFT -> Spectral Centroid, ZCR, MFCC (13 hệ số)
        n_fft, hop = 2048, 512
        n_fft_eff = min(n_fft, len(y))
        _, _, Z = stft(
            y, fs=sr, window="hann", nperseg=n_fft_eff,
            noverlap=max(n_fft_eff - hop, 1), boundary=None, padded=False,
        )
        S = np.abs(Z).astype("float32")
        freqs = np.fft.rfftfreq(n_fft_eff, 1.0 / sr)
        centroid = (freqs[:, None] * S).sum(axis=0) / np.maximum(S.sum(axis=0), 1e-10)
        rec["spectral_centroid"] = round(float(np.mean(centroid)), 3)
        rec["spectral_centroid_std"] = round(float(np.std(centroid)), 3)

        a, b = y[:-1], y[1:]
        rec["zcr"] = round(float(0.5 * np.mean(np.abs(np.sign(a) - np.sign(b)))), 5) if len(a) else 0.0

        mel_fb = get_mel_fb(sr, n_fft_eff, 40)
        log_mel = 10.0 * np.log10(np.maximum(mel_fb @ (S ** 2), 1e-10))
        mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:13]
        rec["mfcc_mean"] = [round(float(v), 4) for v in mfcc.mean(axis=1)]
        rec["mfcc_std"] = [round(float(v), 4) for v in mfcc.std(axis=1)]

        # Pitch / F0 bằng YIN với khung tự co giãn theo sample rate
        import librosa

        if len(y) >= 2048:
            f0_frame = min(max(2048, int(math.ceil(2.2 * sr / 50.0 / 512)) * 512), len(y))
            hop_f0 = 512 if sr <= 48000 else 1024
            f0 = librosa.yin(y, fmin=50, fmax=400, sr=sr, frame_length=f0_frame, hop_length=hop_f0)
            voiced = f0[(f0 > 50) & (f0 < 400) & np.isfinite(f0)]
            rec["pitch_median"] = round(float(np.median(voiced)), 3) if len(voiced) else None
            rec["pitch_mean"] = round(float(np.mean(voiced)), 3) if len(voiced) else None
            rec["voiced_ratio"] = round(float(len(voiced) / len(f0)), 4)
        else:
            rec["pitch_median"] = None
            rec["pitch_mean"] = None
            rec["voiced_ratio"] = 0.0
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def aggregate_audio_eda(dataset: str, folder: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp các chỉ số Audio EDA từ danh sách bản ghi âm thanh."""
    stats = label_stats(records)
    counts = stats["label_counts"]
    total = stats["total_files"]
    readable = [r for r in records if r["readable"]]
    broken = [r for r in records if not r["readable"]]
    dups = duplicate_groups(records)

    ext_counts = Counter(r["ext"] for r in records)
    sr_counts = Counter(r.get("sample_rate") for r in readable)
    ch_counts = Counter(r.get("channels") for r in readable)
    bit_counts = Counter(r.get("bit_depth") for r in readable)
    fmt_counts = Counter(r.get("format") for r in readable)

    issue_keys = ("clipping", "noisy", "too_quiet", "too_loud")
    quality = {k: sum(bool(r[k]) for r in readable) for k in issue_keys}
    quality["any_issue"] = sum(any(r[k] for k in issue_keys) for r in readable)
    quality["high_silence"] = sum(bool(r["high_silence"]) for r in readable)

    return {
        "dataset": dataset,
        "modality": "audio",
        "path": str(folder),
        "non_audio_extensions": list_files(folder, AUDIO_EXTS)[1],
        "format": {
            "counts": dict(sorted(ext_counts.items())),
            "container_counts": dict(fmt_counts),
            "sample_rate_counts": {str(k): v for k, v in sorted(sr_counts.items())},
            "channel_counts": {str(k): v for k, v in sorted(ch_counts.items())},
            "bit_depth_counts": {str(k): v for k, v in sorted(bit_counts.items(), key=lambda kv: str(kv[0]))},
        },
        "duration": quantiles([r["duration"] for r in readable]),
        "quality": {
            "thresholds": {
                "silence_dbfs_lt": SILENCE_DBFS,
                "too_quiet_rms_dbfs_lt": LOW_VOLUME_DBFS,
                "too_loud_rms_dbfs_gt": HIGH_VOLUME_DBFS,
                "clipped_sample_ratio_gt": 0.001,
                "noise_floor_dbfs_gt": AUDIO_NOISE_FLOOR_DBFS,
                "noise_floor_lowest_frame_ratio": AUDIO_NOISE_FRAME_RATIO,
                "high_silence_ratio_gt": 0.5,
            },
            "counts": quality,
            "percentages": {k: round(100 * v / max(len(readable), 1), 2) for k, v in quality.items()},
            "rms_dbfs": quantiles([r["rms_dbfs"] for r in readable]),
            "peak_dbfs": quantiles([r["peak_dbfs"] for r in readable]),
            "noise_floor_dbfs": quantiles([r["noise_floor_dbfs"] for r in readable]),
            "silence_ratio": quantiles([r["silence_ratio"] for r in readable]),
            "longest_silence_sec": quantiles([r["longest_silence_sec"] for r in readable]),
            "clipped_sample_ratio": quantiles([r["clipped_sample_ratio"] for r in readable]),
        },
        "features": {
            "zcr": quantiles([r["zcr"] for r in readable]),
            "spectral_centroid": quantiles([r["spectral_centroid"] for r in readable]),
            "pitch_median": quantiles([r["pitch_median"] for r in readable if r.get("pitch_median") is not None]),
            "voiced_ratio": quantiles([r["voiced_ratio"] for r in readable]),
            "mfcc_mean_per_coeff": {
                f"MFCC{i + 1}": round(float(np.mean([r["mfcc_mean"][i] for r in readable])), 4)
                for i in range(13)
            },
            "mfcc_mean_by_class": {
                e: {
                    f"MFCC{i + 1}": round(float(np.mean([r["mfcc_mean"][i] for r in readable if r["label"] == e])), 3)
                    for i in range(13)
                }
                for e in EMOTIONS
                if any(r["label"] == e for r in readable)
            },
            "per_class_summary": {
                e: {
                    "count": counts[e],
                    "duration_mean": safe_mean([r["duration"] for r in readable if r["label"] == e]),
                    "rms_dbfs_mean": safe_mean([r["rms_dbfs"] for r in readable if r["label"] == e]),
                    "silence_ratio_mean": safe_mean([r["silence_ratio"] for r in readable if r["label"] == e]),
                    "zcr_mean": safe_mean([r["zcr"] for r in readable if r["label"] == e]),
                    "spectral_centroid_mean": safe_mean([r["spectral_centroid"] for r in readable if r["label"] == e]),
                    "pitch_median_mean": safe_mean(
                        [r["pitch_median"] for r in readable if r["label"] == e and r.get("pitch_median") is not None]
                    ),
                }
                for e in EMOTIONS
            },
        },
        "errors": {
            "broken_count": len(broken),
            "broken_rate": round(100 * len(broken) / max(total, 1), 3),
            "samples": [{"path": r["path"], "error": r["error"]} for r in broken[:30]],
            "duplicate_groups": len(dups),
            "duplicate_excess": sum(len(p) - 1 for p in dups),
            "duplicate_examples": dups[:10],
        },
        **stats,
    }


def run_audio_eda(dataset: str, folder: Path, max_workers: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files, _ = list_files(folder, AUDIO_EXTS)
    jobs = [(dataset, p.relative_to(folder).as_posix(), str(p)) for p in files]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(analyze_one_audio, jobs, chunksize=16))
    return aggregate_audio_eda(dataset, folder, records), records
