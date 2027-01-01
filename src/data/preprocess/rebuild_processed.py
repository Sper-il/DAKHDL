"""Làm lại toàn bộ tiền xử lý từ data/raw -> data/processed (duy nhất một thư mục đầu ra).

Chạy: python -m src.data.preprocess.rebuild_processed --workers 8

Đặc tả đã chốt với người dùng:
  - Input: data/raw (theo manifest splits ở results/eda/splits, đã gồm cách ly 39 ảnh gần trùng).
  - Output: data/processed/{dataset}/{split}/{label}/... (không tạo thư mục khác).
  - Ảnh: RGB, khung vuông thống nhất (căn giữa mặt khi Haar phát hiện, center-crop
    vuông 90% cạnh ngắn nhất khi trượt), resize 224x224, PNG.
  - Âm thanh: mono 16 kHz, trim khoảng lặng biên, chuẩn hóa RMS -20 dBFS, đúng 3 giây, WAV.
  - Cân bằng VẬT LÝ trên đĩa, KHÔNG trộn split (manifest đã chia train/validation
    trước khi xử lý; bản augment của split nào chỉ sinh từ ảnh gốc của split đó):
      face_train train      -> đúng 5000 ảnh/lớp (lớp nhiều hơn 5000: lấy mẫu xác
                               định 5000 ảnh gốc, không augment; lớp ít hơn: giữ
                               toàn bộ ảnh gốc rồi bổ sung bản augment tới 5000).
      face_train validation -> đúng 300 ảnh/lớp theo đúng quy tắc trên
                               (lớp nhiều hơn 300: lấy mẫu xác định 300 ảnh gốc;
                               lớp ít hơn: bổ sung bản augment tới 300).
      audio_train train     -> đúng 152 mẫu/lớp (bằng lớp nhiều nhất hiện có;
                               neutral 76 -> bổ sung 76 bản augmentation sóng âm thành WAV).
  - face_test/audio_test và audio validation: chỉ tiền xử lý, giữ nguyên số mẫu gốc.
  - Gốc data/processed giữ: 4 *_index.csv, preprocess_stats.json, balancing.json, balanced_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import soundfile as sf

from .audio_preprocess import preprocess_audio_array
from ..common import EMOTIONS, ROOT
from .augmentations import augment_waveform
from .image_preprocess import preprocess_image_array
from .augmentations import augment_image
from .config import LABEL_TO_INDEX

RAW_DIR = ROOT / "data" / "raw"
SPLITS_DIR = ROOT / "results" / "eda" / "splits"
OUT_DIR = ROOT / "data" / "processed"
FACE_TRAIN_TARGET = 5000
FACE_VALIDATION_TARGET = 300
AUDIO_TRAIN_TARGET = 152
SEED = 2027


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _remove_tree(path: Path) -> None:
    """Xoá cây thư mục triệt để trên Windows (xử lý file/thư mục read-only và khóa tạm)."""
    if not path.exists():
        return
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            fp = Path(root) / name
            try:
                fp.chmod(0o600)
            except OSError:
                pass
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        for name in dirs:
            dp = Path(root) / name
            try:
                dp.chmod(0o700)
            except OSError:
                pass
            try:
                dp.rmdir()
            except OSError:
                shutil.rmtree(dp, ignore_errors=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _clean_out_dir(out_dir: Path) -> None:
    assert out_dir.resolve() == (ROOT / "data" / "processed").resolve(), out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    import time

    for child in list(out_dir.iterdir()):
        for attempt in range(10):
            if child.is_dir():
                _remove_tree(child)
            elif child.exists():
                try:
                    child.chmod(0o600)
                except OSError:
                    pass
                child.unlink(missing_ok=True)
            if not child.exists():
                break
            time.sleep(1.0)
        if child.exists():
            raise RuntimeError(f"Không xoá được thư mục cũ: {child}")


def _read_manifest(dataset: str) -> list[dict[str, str]]:
    path = SPLITS_DIR / f"{dataset}_manifest.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def image_job(job: dict[str, Any]) -> dict[str, Any]:
    dst = Path(job["dst"])
    row: dict[str, Any] = {**job, "status": "ok", "error": "", "sum_rgb": [0.0, 0.0, 0.0],
                           "sumsq_rgb": [0.0, 0.0, 0.0], "n_pixels": 0}
    try:
        raw = np.fromfile(job["src"], dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            raise ValueError("Đọc ảnh thô thất bại")
        arr, _info = preprocess_image_array(img)
        if job["augmented"]:
            arr = augment_image(arr, random.Random(int(job["seed"])))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dst), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise RuntimeError("Ghi PNG thất bại")
        px = arr.reshape(-1, 3).astype(np.float64)
        row["sum_rgb"] = px.sum(axis=0).tolist()
        row["sumsq_rgb"] = (px * px).sum(axis=0).tolist()
        row["n_pixels"] = int(px.shape[0])
        row["face_detected"] = int(_info["face_detected"])
        row["crop_mode"] = _info["crop_mode"]
    except Exception as exc:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def audio_job(job: dict[str, Any]) -> dict[str, Any]:
    dst = Path(job["dst"])
    row: dict[str, Any] = {**job, "status": "ok", "error": "", "mel_bin_sum": None,
                           "mel_bin_sumsq": None, "mel_frames": 0}
    try:
        y, sr = sf.read(job["src_raw"], dtype="float32", always_2d=False)
        fixed, mel, _info = preprocess_audio_array(y, sr)
        if job["augmented"]:
            fixed = augment_waveform(fixed, 16000, random.Random(int(job["seed"])))
        else:
            row["mel_bin_sum"] = mel.astype(np.float64).sum(axis=1).tolist()
            row["mel_bin_sumsq"] = (mel.astype(np.float64) ** 2).sum(axis=1).tolist()
            row["mel_frames"] = int(mel.shape[1])
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), fixed, 16000, subtype="PCM_16")
        row["orig_sample_rate"] = int(sr)
        row["orig_channels"] = 2 if y.ndim > 1 else 1
    except Exception as exc:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _balanced_face_split_jobs(
    *,
    out_dir: Path,
    dataset: str,
    split: str,
    srows: list[dict[str, str]],
    target: int,
) -> list[dict[str, Any]]:
    """Sinh job cân bằng vật lý cho một split Face đã được manifest tách sẵn.

    Mỗi lớp luôn có đúng ``target`` đầu ra:
    - Lớp có ít nhất ``target`` ảnh gốc: chọn xác định ``target`` ảnh gốc, không augment.
    - Lớp có ít hơn ``target`` ảnh gốc: giữ toàn bộ ảnh gốc, rồi augment vòng tròn
      từ chính các ảnh gốc của split đó cho tới đủ ``target``.

    Việc sắp xếp mẫu bằng hash riêng cho từng split giúp lựa chọn/lao động
    augment không trộn lẫn giữa train và validation.
    """
    jobs: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in srows:
        by_label[r["label"]].append(r)

    for label in EMOTIONS:
        pool = sorted(
            by_label.get(label, []),
            key=lambda r: _rank(f"face-{split}-select", label, r["sha256"]),
        )
        if not pool:
            raise ValueError(f"Split {split} thiếu toàn bộ lớp {label}; không thể cân bằng vật lý.")

        chosen = pool[:target]
        for r in chosen:
            jobs.append({
                "dataset": dataset, "split": split, "label": label, "kind": "original",
                "src": str(RAW_DIR / dataset / r["relative_path"]),
                "source_path": r["relative_path"], "augmented": False, "seed": 0,
                "dst": str(out_dir / dataset / split / label / (Path(r["relative_path"]).stem + ".png")),
            })

        # Chỉ augment khi số ảnh gốc thực tế thấp hơn mục tiêu. Khi pool lớn hơn
        # target thì chosen đã đủ target nên vòng này tự nhiên không chạy.
        for copy_idx in range(target - len(chosen)):
            r = pool[copy_idx % len(pool)]
            seed = int(_rank("face-aug", dataset, split, label, r["sha256"], str(copy_idx))[:8], 16)
            jobs.append({
                "dataset": dataset, "split": split, "label": label, "kind": "augmented-copy",
                "src": str(RAW_DIR / dataset / r["relative_path"]),
                "source_path": r["relative_path"], "augmented": True, "seed": seed,
                "dst": str(out_dir / dataset / split / label /
                           f'{Path(r["relative_path"]).stem}__aug{copy_idx:04d}.png'),
            })
    return jobs


def build_face_jobs(out_dir: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    # Manifest đã chia split trước khi tiền xử lý. Train và validation được cân
    # bằng độc lập với mục tiêu khác nhau; face_test không bao giờ bị đụng tới.
    targets = {"train": FACE_TRAIN_TARGET, "validation": FACE_VALIDATION_TARGET}
    for dataset in ["face_train", "face_test"]:
        rows = _read_manifest(dataset)
        for split in sorted({r["split"] for r in rows}):
            srows = [r for r in rows if r["split"] == split]
            if dataset == "face_train" and split in targets:
                jobs.extend(_balanced_face_split_jobs(
                    out_dir=out_dir,
                    dataset=dataset,
                    split=split,
                    srows=srows,
                    target=targets[split],
                ))
            else:
                for r in srows:
                    jobs.append({
                        "dataset": dataset, "split": split, "label": r["label"], "kind": "original",
                        "src": str(RAW_DIR / dataset / r["relative_path"]),
                        "source_path": r["relative_path"], "augmented": False, "seed": 0,
                        "dst": str(out_dir / dataset / split / r["label"] / (Path(r["relative_path"]).stem + ".png")),
                    })
    return jobs


def build_audio_jobs(out_dir: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for dataset in ["audio_train", "audio_test"]:
        rows = _read_manifest(dataset)
        for split in sorted({r["split"] for r in rows}):
            srows = [r for r in rows if r["split"] == split]
            if dataset == "audio_train" and split == "train":
                by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
                for r in srows:
                    by_label[r["label"]].append(r)
                for label in EMOTIONS:
                    pool = sorted(by_label.get(label, []), key=lambda r: r["relative_path"])
                    for r in pool:
                        jobs.append({
                            "dataset": dataset, "split": split, "label": label, "kind": "original",
                            "src_raw": str(RAW_DIR / dataset / r["relative_path"]),
                            "source_path": r["relative_path"], "augmented": False, "seed": 0,
                            "dst": str(out_dir / dataset / split / label / (Path(r["relative_path"]).stem + ".wav")),
                        })
                    for copy_idx in range(AUDIO_TRAIN_TARGET - len(pool)):
                        r = pool[copy_idx % len(pool)]
                        seed = int(_rank("audio-aug", dataset, label, r["sha256"], str(copy_idx))[:8], 16)
                        jobs.append({
                            "dataset": dataset, "split": split, "label": label, "kind": "augmented-copy",
                            "src_raw": str(RAW_DIR / dataset / r["relative_path"]),
                            "source_path": r["relative_path"], "augmented": True, "seed": seed,
                            "dst": str(out_dir / dataset / split / label /
                                       f'{Path(r["relative_path"]).stem}__aug{copy_idx:04d}.wav'),
                        })
            else:
                for r in srows:
                    jobs.append({
                        "dataset": dataset, "split": split, "label": r["label"], "kind": "original",
                        "src_raw": str(RAW_DIR / dataset / r["relative_path"]),
                        "source_path": r["relative_path"], "augmented": False, "seed": 0,
                        "dst": str(out_dir / dataset / split / r["label"] / (Path(r["relative_path"]).stem + ".wav")),
                    })
    return jobs


def write_index(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def summarize(rows: list[dict[str, Any]], fields: list[str]) -> dict[str, Any]:
    by_split: dict[str, Any] = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        by_split[split] = {
            "total": len(sub),
            "ok": sum(1 for r in sub if r["status"] == "ok"),
            "errors": sum(1 for r in sub if r["status"] != "ok"),
            "by_label": dict(sorted(Counter(r["label"] for r in sub).items())),
        }
    return {"total": len(rows), "ok": sum(1 for r in rows if r["status"] == "ok"), "by_split": by_split}


def main() -> None:
    parser = argparse.ArgumentParser(description="Làm lại tiền xử lý + cân bằng từ data/raw vào data/processed.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()
    out_dir: Path = args.out_dir

    _clean_out_dir(out_dir)
    face_jobs = build_face_jobs(out_dir)
    audio_jobs = build_audio_jobs(out_dir)
    print(f"[REBUILD] face jobs={len(face_jobs):,} audio jobs={len(audio_jobs):,}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        face_res = list(pool.map(image_job, face_jobs, chunksize=64))
    print(f"[REBUILD] face ok={sum(r['status'] == 'ok' for r in face_res):,}/{len(face_res):,}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        audio_res = list(pool.map(audio_job, audio_jobs, chunksize=16))
    print(f"[REBUILD] audio ok={sum(r['status'] == 'ok' for r in audio_res):,}/{len(audio_res):,}", flush=True)

    # Thống kê chuẩn hóa ảnh: chỉ từ face_train Train sau cân bằng (gồm augmented, vẫn chỉ Train).
    ft_train = [r for r in face_res if r["dataset"] == "face_train" and r["split"] == "train" and r["status"] == "ok"]
    sums = np.zeros(3); sumsqs = np.zeros(3); total_px = 0
    for r in ft_train:
        sums += np.array(r["sum_rgb"], dtype=np.float64)
        sumsqs += np.array(r["sumsq_rgb"], dtype=np.float64)
        total_px += int(r["n_pixels"])
    mean255 = (sums / max(total_px, 1)).tolist()
    std255 = [math.sqrt(max(sumsqs[i] / max(total_px, 1) - mean255[i] ** 2, 0.0)) for i in range(3)]

    # Thống kê log-mel: chỉ từ các file gốc của audio_train Train.
    at_train_orig = [r for r in audio_res if r["dataset"] == "audio_train" and r["split"] == "train"
                     and r["kind"] == "original" and r["status"] == "ok" and r["mel_bin_sum"]]
    mel_mean: list[float] = []
    mel_std: list[float] = []
    if at_train_orig:
        frames = sum(int(r["mel_frames"]) for r in at_train_orig)
        bsum = np.zeros(64); bsumsq = np.zeros(64)
        for r in at_train_orig:
            bsum += np.array(r["mel_bin_sum"], dtype=np.float64)
            bsumsq += np.array(r["mel_bin_sumsq"], dtype=np.float64)
        m = bsum / max(frames, 1)
        mel_mean = [round(float(v), 4) for v in m]
        mel_std = [round(float(math.sqrt(max(bsumsq[i] / max(frames, 1) - m[i] ** 2, 0.0))), 4) for i in range(64)]

    def original_train_counts(dataset: str) -> dict[str, int]:
        rows = _read_manifest(dataset)
        c = Counter(r["label"] for r in rows if r["split"] == "train")
        return {e: int(c.get(e, 0)) for e in EMOTIONS}

    def class_weight_block(dataset: str, balanced_total: int) -> dict[str, Any]:
        orig = original_train_counts(dataset)
        tot = sum(orig.values())
        inverse = {e: round(tot / (7 * orig[e]), 4) if orig[e] else None for e in EMOTIONS}
        return {
            "fit_scope": "chỉ từ split train trong manifest (trước cân bằng vật lý)",
            "original_train_counts": orig,
            "balanced_train_counts": {e: balanced_total for e in EMOTIONS},
            "weights_after_physical_balance": {e: 1.0 for e in EMOTIONS},
            "inverse_weights_reference_from_original": inverse,
        }

    face_fields = ["dataset", "split", "label", "label_index", "source_path", "output_path", "kind",
                   "status", "error", "face_detected", "crop_mode"]
    audio_fields = ["dataset", "split", "label", "label_index", "source_path", "output_path", "kind",
                    "status", "error", "orig_sample_rate", "orig_channels"]
    summaries: dict[str, Any] = {}
    for dataset in ["face_train", "face_test"]:
        rows = [{
            "dataset": r["dataset"], "split": r["split"], "label": r["label"],
            "label_index": LABEL_TO_INDEX.get(r["label"], ""), "source_path": r["source_path"],
            "output_path": Path(r["dst"]).relative_to(ROOT).as_posix(), "kind": r["kind"],
            "status": r["status"], "error": r["error"],
            "face_detected": r.get("face_detected", ""), "crop_mode": r.get("crop_mode", ""),
        } for r in face_res if r["dataset"] == dataset]
        write_index(out_dir / f"{dataset}_index.csv", rows, face_fields)
        summaries[dataset] = summarize(rows, face_fields)
    for dataset in ["audio_train", "audio_test"]:
        rows = [{
            "dataset": dataset, "split": r["split"], "label": r["label"],
            "label_index": LABEL_TO_INDEX.get(r["label"], ""), "source_path": r["source_path"],
            "output_path": Path(r["dst"]).relative_to(ROOT).as_posix(), "kind": r["kind"],
            "status": r["status"], "error": r["error"],
            "orig_sample_rate": r.get("orig_sample_rate", ""), "orig_channels": r.get("orig_channels", ""),
        } for r in audio_res if r["dataset"] == dataset]
        write_index(out_dir / f"{dataset}_index.csv", rows, audio_fields)
        summaries[dataset] = summarize(rows, audio_fields)

    balancing = {
        "spec": (
            "Manifest đã chia train/validation trước tiền xử lý; mỗi split được cân bằng "
            "vật lý độc lập bằng ảnh gốc của chính split đó. Face train=5000 ảnh/lớp, "
            "face validation=300 ảnh/lớp; Audio train=152 mẫu/lớp. Test giữ nguyên."
        ),
        "face_train": class_weight_block("face_train", FACE_TRAIN_TARGET),
        "face_validation": {
            "fit_scope": "chỉ từ split validation trong manifest (trước cân bằng vật lý)",
            "target_per_class": FACE_VALIDATION_TARGET,
            "rule": (
                "Lớp nhiều hơn 300 ảnh gốc: chọn xác định 300 ảnh gốc, không augment; "
                "lớp ít hơn 300: giữ toàn bộ ảnh gốc rồi augment tới đủ 300."
            ),
        },
        "audio_train": class_weight_block("audio_train", AUDIO_TRAIN_TARGET),
        "note": "Train/face-validation đã cân bằng trên đĩa nên không dùng thêm class weight/balanced sampler khi train.",
    }
    stats = {
        "spec_version": "rebuild-raw-to-processed-v3-square-crop-face-val-balanced",
        "input_dir": "data/raw",
        "output_dir": "data/processed",
        "datasets": summaries,
        "label_index": dict(LABEL_TO_INDEX),
        "image_normalization": {
            "fit_scope": "face_train train (sau cân bằng vật lý) trong data/processed",
            "mean_255": [round(v, 4) for v in mean255],
            "std_255": [round(v, 4) for v in std255],
            "mean_01": [round(v / 255.0, 6) for v in mean255],
            "std_01": [round(v / 255.0, 6) for v in std255],
        },
        "audio_normalization": {
            "fit_scope": "audio_train train (file gốc) — log-mel 64 bin",
            "mean_per_bin": mel_mean,
            "std_per_bin": mel_std,
            "note": "WAV đầu ra không cần chuẩn hóa này; chỉ dùng nếu trích log-mel trực tiếp khi train.",
        },
        "face_train_class_weights": balancing["face_train"]["inverse_weights_reference_from_original"],
        "audio_train_class_weights": balancing["audio_train"]["inverse_weights_reference_from_original"],
        "balancing": balancing,
    }
    for name, payload in [("preprocess_stats.json", stats), ("balancing.json", balancing)]:
        (out_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "balanced_summary.json").write_text(
        json.dumps({"datasets": summaries, "total_ok": sum(s["ok"] for s in summaries.values())},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[REBUILD] Hoàn tất -> {out_dir}", flush=True)
    for ds, s in summaries.items():
        print(f"  {ds}: ok={s['ok']:,}/{s['total']:,}", flush=True)


if __name__ == "__main__":
    main()
