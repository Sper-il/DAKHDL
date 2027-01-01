"""Kiểm toán rò rỉ dữ liệu (data leakage) cho toàn bộ pipeline EDA -> tiền xử lý.

Chạy: python -m src.data.audit.leakage_audit

Các kiểm tra:
  1. Manifest mục 3.6 phủ đúng 100% file thô, mỗi file thuộc đúng một split.
  2. Không trùng SHA-256 nội dung giữa train/validation/test (cùng và liên bộ).
  3. Chia âm thanh train/validation tách theo actor; speaker của audio_test tách biệt.
  4. Index tiền xử lý khớp manifest, không file nguồn/đầu ra nào xuất hiện ở hai split.
  5. Hash nội dung file đã tiền xử lý (PNG/WAV/NPY) không va chạm giữa các split.
  6. dHash (băm thị giác) của ảnh không trùng giữa các vùng train/validation/test.
  7. Thống kê chuẩn hóa và class weight trong preprocess_stats.json khớp với
     giá trị tính lại CHỈ từ train split (chứng minh không fit từ validation/test).

Kết quả ghi vào results/eda/leakage_audit.json. Lưu ý giới hạn: face không có
subject ID nên không thể chứng minh tách theo danh tính người cho riêng ảnh;
kiểm tra ở đây dựa trên hash nội dung và nguồn dữ liệu độc lập.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..common import ROOT
from ..preprocess.config import AUDIO_DATASETS, DATASETS, IMAGE_DATASETS

SPLITS_DIR = ROOT / "results" / "eda" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
STATS_PATH = PROCESSED_DIR / "preprocess_stats.json"
OUT_PATH = ROOT / "results" / "eda" / "leakage_audit.json"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash_64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, :-1] > small[:, 1:]).astype(np.uint8).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def audit_one_image(args: tuple[str, str, str, str]) -> dict[str, Any]:
    """args = (dataset, split, label, output_path tuyệt đối)."""
    dataset, split, label, out = args
    img = cv2.imread(out, cv2.IMREAD_GRAYSCALE)
    res: dict[str, Any] = {
        "dataset": dataset, "split": split, "label": label, "path": out,
        "sha256": _sha256_file(out), "dhash": None, "sum": 0.0, "sumsq": 0.0, "n": 0,
    }
    if img is not None:
        res["dhash"] = _dhash_64(img)
    color = cv2.imread(out, cv2.IMREAD_COLOR)
    if color is not None:
        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float64)
        res["sum"] = float(rgb.sum(axis=0).sum())
        res["sumsq"] = float((rgb ** 2).sum(axis=0).sum())
        res["n"] = int(rgb.shape[0] * 3)
    return res


def audit_one_audio(args: tuple[str, str, str, str, str, str]) -> dict[str, Any]:
    """args = (dataset, split, label, kind, wav_path, npy_path) — npy_path có thể rỗng."""
    dataset, split, label, kind, wav, npy = args
    res: dict[str, Any] = {
        "dataset": dataset, "split": split, "label": label, "kind": kind, "wav": wav, "npy": npy,
        "wav_sha256": _sha256_file(wav),
        "npy_sha256": _sha256_file(npy) if npy and os.path.isfile(npy) else None,
        "bin_sum": None, "bin_sumsq": None, "bin_frames": 0,
    }
    if dataset == "audio_train" and split == "train" and npy and os.path.isfile(npy):
        arr = np.load(npy).astype(np.float64)
        res["bin_sum"] = arr.sum(axis=1).tolist()
        res["bin_sumsq"] = (arr ** 2).sum(axis=1).tolist()
        res["bin_frames"] = int(arr.shape[1])
    return res


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: dict[str, Any]) -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", **detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}", flush=True)

    manifests: dict[str, list[dict[str, str]]] = {}
    indexes: dict[str, list[dict[str, str]]] = {}
    for ds in DATASETS:
        manifests[ds] = read_csv(SPLITS_DIR / f"{ds}_manifest.csv")
        indexes[ds] = read_csv(PROCESSED_DIR / f"{ds}_index.csv")

    # 1-3. Manifest: phủ đủ, không trùng, tách split/nhóm, không tràn sang test
    quarantine_path = ROOT / "results" / "eda" / "quarantine_face_val_dhash.json"
    quarantined_face: set[str] = set()
    if quarantine_path.exists():
        quarantined_face = set(json.loads(quarantine_path.read_text(encoding="utf-8")).get("quarantined_files", []))
    for ds in DATASETS:
        rows = manifests[ds]
        modality = "image" if ds in IMAGE_DATASETS else "audio"
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"} if modality == "image" else {".wav"}
        on_disk = {
            p.relative_to(RAW_DIR / ds).as_posix()
            for p in (RAW_DIR / ds).rglob("*")
            if p.is_file() and p.suffix.lower() in exts
        }
        if ds == "face_train" and quarantined_face:
            on_disk -= quarantined_face
        in_manifest = {r["relative_path"] for r in rows}
        check(
            f"{ds}: manifest khớp 100% file thô trên đĩa",
            on_disk == in_manifest and len(rows) == len(on_disk),
            {"manifest_rows": len(rows), "disk_files": len(on_disk),
             "missing_in_manifest": len(on_disk - in_manifest), "extra_in_manifest": len(in_manifest - on_disk)},
        )
        by_split_hash: dict[str, set[str]] = defaultdict(set)
        for r in rows:
            by_split_hash[r["split"]].add(r["sha256"])
        splits = list(by_split_hash)
        overlaps = {
            f"{splits[i]} vs {splits[j]}": len(by_split_hash[splits[i]] & by_split_hash[splits[j]])
            for i in range(len(splits)) for j in range(i + 1, len(splits))
        }
        check(
            f"{ds}: không trùng SHA-256 giữa các split",
            all(v == 0 for v in overlaps.values()) and len(rows) == len({r["sha256"] for r in rows}),
            {"unique_sha256": len({r["sha256"] for r in rows}), "rows": len(rows), "pairwise_overlap": overlaps},
        )

    # Liên bộ cùng modality
    for a, b in [("face_train", "face_test"), ("audio_train", "audio_test")]:
        ha = {r["sha256"] for r in manifests[a]}
        hb = {r["sha256"] for r in manifests[b]}
        check(f"Không trùng SHA-256 liên bộ {a} vs {b}", len(ha & hb) == 0, {"overlap": len(ha & hb)})

    # Nhóm người: audio actor disjoint; speaker của test không thuộc bộ train
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ds in DATASETS:
        for r in manifests[ds]:
            groups[(ds, r["split"])].add(r["group_id"])
    at_train = groups[("audio_train", "train")]
    at_val = groups[("audio_train", "validation")]
    audio_test_speakers = groups[("audio_test", "test")]
    check(
        "audio_train train/validation tách theo actor",
        len(at_train & at_val) == 0,
        {"train_actors": len(at_train), "validation_actors": len(at_val), "overlap": len(at_train & at_val)},
    )
    check(
        "Speaker audio_test không xuất hiện trong audio_train",
        len(audio_test_speakers & (at_train | at_val)) == 0,
        {"audio_test_speakers": sorted(audio_test_speakers)},
    )

    # 4. Index tiền xử lý khớp manifest
    for ds in DATASETS:
        man = {(r["relative_path"], r["split"], r["label"]) for r in manifests[ds]}
        idx = indexes[ds]
        idx_keys = {(r["source_path"], r["split"], r["label"]) for r in idx}
        outputs = [r["output_path"] for r in idx]
        # Cân bằng vật lý: lớp nhiều hơn mục tiêu bị lấy mẫu xuống, lớp ít hơn có thêm
        # bản augmented-copy sinh từ chính split đó. Vì vậy tập nguồn trong index là
        # tập con của manifest và mọi dòng phải khớp đúng (nguồn, split, nhãn) trong manifest.
        check(
            f"{ds}: index tiền xử lý khớp manifest, 100% ok, đầu ra duy nhất",
            idx_keys.issubset(man)
            and all(r["status"] == "ok" for r in idx)
            and len(outputs) == len(set(outputs))
            and all((ROOT / o).exists() if not Path(o).is_absolute() else Path(o).exists() for o in outputs),
            {"index_rows": len(idx), "manifest_rows": len(manifests[ds]),
             "unique_sources_used": len(idx_keys), "unique_outputs": len(set(outputs))},
        )

    workers = min(8, max(1, (os.cpu_count() or 4) - 2))

    # 5-6. Hash nội dung đầu ra đã tiền xử lý + dHash ảnh
    image_jobs: list[tuple[str, str, str, str]] = []
    for ds in IMAGE_DATASETS:
        for r in indexes[ds]:
            out = r["output_path"]
            abspath = str(Path(out) if Path(out).is_absolute() else ROOT / out)
            image_jobs.append((ds, r["split"], r["label"], abspath))
    print(f"[AUDIT] Đang hash {len(image_jobs):,} ảnh đã tiền xử lý ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        image_res = list(pool.map(audit_one_image, image_jobs, chunksize=128))

    def boundary_collisions(records: list[dict[str, Any]], key: str) -> dict[str, int]:
        """Đếm va chạm hash giữa các vùng độc lập: train|validation|test của từng bộ + chéo train/test."""
        zones: dict[str, set[Any]] = defaultdict(set)
        for rec in records:
            if rec.get(key) is None:
                continue
            zone = f"{rec['dataset']}:{rec['split']}"
            zones[zone].add(rec[key])
        names = sorted(zones)
        return {
            f"{names[i]} vs {names[j]}": len(zones[names[i]] & zones[names[j]])
            for i in range(len(names)) for j in range(i + 1, len(names))
        }

    proc_hash = boundary_collisions(image_res, "sha256")
    check(
        "Nội dung PNG đã tiền xử lý không va chạm giữa các split/bộ",
        all(v == 0 for v in proc_hash.values()),
        proc_hash,
    )
    dhash = boundary_collisions(image_res, "dhash")
    check(
        "dHash ảnh không trùng giữa các split/bộ",
        all(v == 0 for v in dhash.values()),
        dhash,
    )

    # 7a. Tính lại thống kê ảnh từ face_train train và so với stats.json
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    tr = [r for r in image_res if r["dataset"] == "face_train" and r["split"] == "train"]
    total_n = sum(r["n"] for r in tr)
    mean_recomputed = sum(r["sum"] for r in tr) / max(total_n, 1)
    var_recomputed = sum(r["sumsq"] for r in tr) / max(total_n, 1) - mean_recomputed ** 2
    std_recomputed = math.sqrt(max(var_recomputed, 0.0))
    expected_mean = float(np.mean(stats["image_normalization"]["mean_255"]))
    expected_std = float(np.mean(stats["image_normalization"]["std_255"]))
    check(
        "Chuẩn hóa ảnh trong stats.json khớp khi tính lại chỉ từ face_train train split",
        abs(mean_recomputed - expected_mean) < 0.05 and abs(std_recomputed - expected_std) < 0.05,
        {"recomputed_mean_255": round(mean_recomputed, 4), "stats_mean_255": round(expected_mean, 4),
         "recomputed_std_255": round(std_recomputed, 4), "stats_std_255": round(expected_std, 4),
         "train_images_used": len(tr)},
    )

    # 5b. Hash âm thanh đã tiền xử lý
    audio_jobs: list[tuple[str, str, str, str, str, str]] = []
    for ds in AUDIO_DATASETS:
        for r in indexes[ds]:
            wav = r["output_path"]
            # data/processed hiện chỉ lưu WAV (không lưu .npy log-mel cạnh file).
            npy = r.get("mel_path", "")
            wav_abs = str(Path(wav) if Path(wav).is_absolute() else ROOT / wav)
            npy_abs = str(Path(npy) if (npy and Path(npy).is_absolute()) else (ROOT / npy if npy else ""))
            audio_jobs.append((ds, r["split"], r["label"], r.get("kind", ""), wav_abs, npy_abs))
    print(f"[AUDIT] Đang hash {len(audio_jobs):,} file WAV đã tiền xử lý ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        audio_res = list(pool.map(audit_one_audio, audio_jobs, chunksize=32))

    wav_hash = boundary_collisions(audio_res, "wav_sha256")
    npy_hash = boundary_collisions(audio_res, "npy_sha256")
    check("File WAV đã tiền xử lý không va chạm giữa các split/bộ", all(v == 0 for v in wav_hash.values()), wav_hash)
    if any(r.get("npy_sha256") for r in audio_res):
        check("File log-mel .npy không va chạm giữa các split/bộ", all(v == 0 for v in npy_hash.values()), npy_hash)

    # 7b. Tính lại thống kê log-mel từ audio_train train và so với stats.json
    # Trích log-mel trực tiếp từ WAV bằng đúng hàm dùng khi train.
    from ..preprocess.audio_preprocess import log_mel
    import soundfile as sf

    atr = [r for r in audio_res if r["dataset"] == "audio_train" and r["split"] == "train"
           and r.get("kind") == "original"]
    if atr:
        bin_sum = np.zeros(64); bin_sumsq = np.zeros(64); frames = 0
        for r in atr:
            y, sr = sf.read(r["wav"], dtype="float32", always_2d=False)
            mel = log_mel(y).astype(np.float64)
            bin_sum += mel.sum(axis=1); bin_sumsq += (mel ** 2).sum(axis=1); frames += mel.shape[1]
        mean_b = bin_sum / max(frames, 1)
        std_b = np.sqrt(np.maximum(bin_sumsq / max(frames, 1) - mean_b ** 2, 0.0))
        exp_mean = np.array(stats["audio_normalization"]["mean_per_bin"], dtype=np.float64)
        exp_std = np.array(stats["audio_normalization"]["std_per_bin"], dtype=np.float64)
        mean_diff = float(np.max(np.abs(mean_b - exp_mean))) if len(exp_mean) == 64 else 999.0
        std_diff = float(np.max(np.abs(std_b - exp_std))) if len(exp_std) == 64 else 999.0
        check(
            "Chuẩn hóa log-mel trong stats.json khớp khi tính lại chỉ từ audio_train train split",
            mean_diff < 0.05 and std_diff < 0.05,
            {"max_mean_diff": round(mean_diff, 4), "max_std_diff": round(std_diff, 4),
             "train_files_used": len(atr), "frames_per_file": 188},
        )
    else:
        check("Chuẩn hóa log-mel trong stats.json khớp khi tính lại chỉ từ audio_train train split", False,
              {"error": "không đủ dữ liệu bin_sum trong audit"})

    # 7c. Class weight khớp đếm train trong manifest (khoá mới: original_train_counts)
    for ds, stats_key in [("face_train", "face_train_class_weights"), ("audio_train", "audio_train_class_weights")]:
        counts = Counter(r["label"] for r in manifests[ds] if r["split"] == "train")
        block = stats.get("balancing", {}).get(ds, {})
        expected = block.get("original_train_counts") or stats.get(stats_key, {}).get("train_counts", {})
        check(
            f"Class weight của {ds} tính từ train split trong manifest",
            bool(expected) and all(int(expected.get(k, -1)) == int(counts.get(k, 0)) for k in expected) and len(counts) == 7,
            {"manifest_train_counts": dict(counts), "stats_train_counts": expected},
        )

    passed = all(c["status"] == "PASS" for c in checks)
    report = {
        "audit": "leakage_audit",
        "overall": "PASS" if passed else "FAIL",
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["status"] == "PASS"),
        "checks": checks,
        "limitations": [
            "Face không có subject ID nên không chứng minh được tách theo danh tính người; "
            "đã kiểm tra bằng SHA-256 nội dung, hash file đã tiền xử lý và dHash thị giác.",
            "Kiểm tra trùng lặp là exact-duplicate và dHash trùng tuyệt đối; ảnh gần giống "
            "nhưng khác nội dung (cùng người khác biểu cảm) không bị coi là rò rỉ ở lượt kiểm này.",
        ],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AUDIT] Tổng kết: {report['checks_passed']}/{report['checks_total']} kiểm tra PASS -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
