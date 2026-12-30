"""Trích xuất đặc trưng và thống kê Image EDA (mục 1.1 – 1.9).

Phát hiện khuôn mặt (1.5) dùng Haar Cascade có sẵn trong repo, không dùng YuNet
hay bất kỳ mô hình tải về.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..common import (
    BLUR_LAPLACIAN_VAR,
    BRIGHT_MEAN,
    DARK_MEAN,
    EMOTIONS,
    IMAGE_EXTS,
    LOW_CONTRAST_STD,
    NOISE_MAD_SIGMA,
    duplicate_groups,
    label_stats,
    list_files,
    quantiles,
    sha256_file,
)

_CASCADE: cv2.CascadeClassifier | None = None


def get_cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        from ..common import CASCADE_PATH

        _CASCADE = cv2.CascadeClassifier(str(CASCADE_PATH))
        if _CASCADE.empty():
            raise RuntimeError(f"Không tải được Haar cascade: {CASCADE_PATH}")
    return _CASCADE


def analyze_one_image(args: tuple[str, str, str]) -> dict[str, Any]:
    """Trích xuất toàn bộ chỉ số của 1 ảnh. Chạy trong tiến trình con."""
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
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            rec["error"] = "cv2.imdecode trả về None"
            return rec
        rec["readable"] = True
        rec["bytes"] = int(path.stat().st_size)
        if img.ndim == 2:
            h, w = img.shape
            channels = 1
            gray = img
        else:
            h, w, channels = img.shape
            gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        rec.update({
            "width": int(w),
            "height": int(h),
            "pixels": int(w * h),
            "aspect_ratio": round(w / max(h, 1), 4),
            "channels": int(channels),
            "is_grayscale": bool(channels == 1),
            "resolution": f"{w}x{h}",
        })

        g = gray.astype(np.float32)
        rec["brightness_mean"] = round(float(g.mean()), 3)
        rec["contrast_std"] = round(float(g.std()), 3)
        rec["laplacian_var"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
        residual = g - cv2.medianBlur(gray, 3).astype(np.float32)
        rec["noise_sigma"] = round(float(1.4826 * np.median(np.abs(residual))), 3)
        rec["dark"] = bool(rec["brightness_mean"] < DARK_MEAN)
        rec["bright"] = bool(rec["brightness_mean"] > BRIGHT_MEAN)
        rec["low_contrast"] = bool(rec["contrast_std"] < LOW_CONTRAST_STD)
        rec["blurry"] = bool(rec["laplacian_var"] < BLUR_LAPLACIAN_VAR)
        rec["noisy"] = bool(rec["noise_sigma"] > NOISE_MAD_SIGMA)

        # Trọng tâm Gaussian để đo độ sáng vùng trung tâm
        cx, cy, cfx, cfy = w / 2.0, h / 2.0, w / 3.0, h / 3.0
        gx = np.exp(-0.5 * ((np.arange(w, dtype=np.float32) - cx) / cfx) ** 2)
        gy = np.exp(-0.5 * ((np.arange(h, dtype=np.float32) - cy) / cfy) ** 2)
        gw = gy[:, None] * gx[None, :]
        rec["center_brightness"] = round(float((g * gw).sum() / max(float(gw.sum()), 1e-6)), 3)

        # Haar Cascade: tăng 2x cho ảnh nhỏ (<100 px) để đủ kích thước tối thiểu
        scale = 2.0 if min(h, w) < 100 else 1.0
        scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else gray
        faces = get_cascade().detectMultiScale(
            scaled, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
        )
        rec["face_count"] = int(len(faces))
        rec["face_detected"] = bool(len(faces) > 0)
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            rec["face_box"] = [int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)]
            rec["face_area_ratio"] = round(float((fw / scale) * (fh / scale) / (w * h)), 4)
            rec["face_center_x_ratio"] = round(float((x + fw / 2) / scaled.shape[1]), 4)
            rec["face_center_y_ratio"] = round(float((y + fh / 2) / scaled.shape[0]), 4)
            rec["face_width_ratio"] = round(float(fw / scaled.shape[1]), 4)
            rec["face_height_ratio"] = round(float(fh / scaled.shape[0]), 4)
    except Exception as exc:  # noqa: BLE001 - ghi lại mọi lỗi đọc/giải mã
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def aggregate_image_eda(dataset: str, folder: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp các chỉ số Image EDA từ danh sách bản ghi ảnh."""
    stats = label_stats(records)
    counts = stats["label_counts"]
    total = stats["total_files"]
    readable = [r for r in records if r["readable"]]
    broken = [r for r in records if not r["readable"]]
    dups = duplicate_groups(records)

    ext_counts = Counter(r["ext"] for r in records)
    resolutions = Counter(r.get("resolution", "") for r in readable)
    aspect_buckets = Counter()
    for r in readable:
        ar = r["aspect_ratio"]
        bucket = "< 0.8 (cao)" if ar < 0.8 else "0.8 - 1.2 (gần vuông)" if ar <= 1.2 else "> 1.2 (rộng)"
        aspect_buckets[bucket] += 1

    issue_keys = ("blurry", "noisy", "dark", "bright", "low_contrast")
    quality = {k: sum(bool(r[k]) for r in readable) for k in issue_keys}
    quality["any_issue"] = sum(any(r[k] for k in issue_keys) for r in readable)

    face_records = [r for r in readable if r.get("face_count", 0) > 0]
    face_count_dist = Counter(min(r["face_count"], 4) for r in readable)
    face_geom = {
        "face_area_ratio": quantiles([r["face_area_ratio"] for r in face_records]),
        "face_center_x_ratio": quantiles([r["face_center_x_ratio"] for r in face_records]),
        "face_center_y_ratio": quantiles([r["face_center_y_ratio"] for r in face_records]),
        "face_width_ratio": quantiles([r["face_width_ratio"] for r in face_records]),
        "face_height_ratio": quantiles([r["face_height_ratio"] for r in face_records]),
    }

    return {
        "dataset": dataset,
        "modality": "image",
        "path": str(folder),
        "non_image_extensions": list_files(folder, IMAGE_EXTS)[1],
        "small_classes": [e for e in EMOTIONS if counts[e] > 0 and counts[e] < 0.25 * max(counts.values())],
        "large_classes": [
            e for e in EMOTIONS if counts[e] > 2.0 * max(float(np.median(list(counts.values()))), 1)
        ],
        "format": {
            "counts": dict(sorted(ext_counts.items())),
            "percentages": {k: round(100 * v / max(total, 1), 2) for k, v in ext_counts.items()},
        },
        "resolution": {
            "unique": len(resolutions),
            "top": dict(resolutions.most_common(12)),
            "width": quantiles([r["width"] for r in readable]),
            "height": quantiles([r["height"] for r in readable]),
            "aspect_ratio": quantiles([r["aspect_ratio"] for r in readable]),
            "aspect_buckets": dict(aspect_buckets),
            "grayscale_count": sum(bool(r["is_grayscale"]) for r in readable),
            "color_count": sum(not r["is_grayscale"] for r in readable),
            "channel_counts": dict(Counter(r["channels"] for r in readable)),
            "file_size_bytes": quantiles([r.get("bytes", 0) for r in readable]),
        },
        "quality": {
            "thresholds": {
                "blur_laplacian_var_lt": BLUR_LAPLACIAN_VAR,
                "noise_mad_sigma_gt": NOISE_MAD_SIGMA,
                "dark_mean_lt": DARK_MEAN,
                "bright_mean_gt": BRIGHT_MEAN,
                "low_contrast_std_lt": LOW_CONTRAST_STD,
            },
            "counts": quality,
            "percentages": {k: round(100 * v / max(len(readable), 1), 2) for k, v in quality.items()},
            "laplacian_var": quantiles([r["laplacian_var"] for r in readable]),
            "noise_sigma": quantiles([r["noise_sigma"] for r in readable]),
            "brightness_mean": quantiles([r["brightness_mean"] for r in readable]),
            "center_brightness": quantiles([r["center_brightness"] for r in readable]),
            "contrast_std": quantiles([r["contrast_std"] for r in readable]),
            "per_class_issue_rate": {
                e: round(
                    100 * sum(
                        1 for r in readable
                        if r["label"] == e and any(r[k] for k in issue_keys)
                    ) / max(sum(1 for r in readable if r["label"] == e), 1),
                    2,
                )
                for e in EMOTIONS
            },
        },
        "face_detection": {
            "detector": "Haar Cascade (haarcascade_frontalface_default.xml, có sẵn trong repo)",
            "detected_count": len(face_records),
            "detected_rate": round(100 * len(face_records) / max(len(readable), 1), 2),
            "count_distribution": {str(k): v for k, v in sorted(face_count_dist.items())},
            "undetected_count": len(readable) - len(face_records),
            **face_geom,
            "per_class_detection_rate": {
                e: round(
                    100 * sum(1 for r in face_records if r["label"] == e)
                    / max(sum(1 for r in readable if r["label"] == e), 1),
                    2,
                )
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
            "cross_dataset_hash_collisions": {},
        },
        **stats,
    }


def run_image_eda(dataset: str, folder: Path, max_workers: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files, _ = list_files(folder, IMAGE_EXTS)
    jobs = [(dataset, p.relative_to(folder).as_posix(), str(p)) for p in files]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(analyze_one_image, jobs, chunksize=64))
    return aggregate_image_eda(dataset, folder, records), records
