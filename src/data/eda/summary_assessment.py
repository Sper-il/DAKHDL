"""Tổng hợp và đánh giá chất lượng dữ liệu (mục 3.1 – 3.7 trong Các bước EDA).

Module này hoạt động trên kết quả EDA của mục 1 và 2 để:
  3.1 tổng hợp vấn đề phát hiện;
  3.2 đánh giá chi tiết mất cân bằng và trọng số lớp;
  3.3 xác định dữ liệu lỗi, trùng lặp và thiếu;
  3.4 đề xuất phương án xử lý dữ liệu;
  3.5 xác định phương pháp tiền xử lý phù hợp;
  3.6 tạo manifest chia Train/Validation 80/20 và giữ nguyên Test;
  3.7 kết luận khả năng sử dụng dữ liệu để huấn luyện mô hình.

Manifest chia tập được ghi vào results/eda/splits/. Việc chia được thực hiện
trước mọi bước fit thống kê hoặc augmentation trong các bước huấn luyện sau.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..common import EMOTIONS, OUT

SPLITS_DIR = OUT / "splits"
SPLIT_SEED_LABEL = "deterministic-sha256-v1"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def infer_group_id(dataset: str, rec: dict[str, Any]) -> tuple[str, str]:
    """Suy ra nhóm chống rò rỉ danh tính/hashing cho từng mẫu."""
    path = rec.get("path", "")
    name = Path(path).name
    if dataset == "audio_train":
        match = re.search(r"-(\d+)\.wav$", name, flags=re.IGNORECASE)
        if match:
            return f"actor_{int(match.group(1)):02d}", "actor (suy từ tên file RAVDESS)"
    if dataset == "audio_test":
        speaker = name.split("_", 1)[0]
        if speaker:
            return f"speaker_{speaker}", "speaker (tiền tố tên file TESS)"
    digest = rec.get("sha256") or path
    return f"sha256:{digest}", "hash nội dung file (không có ID người trong metadata)"


def build_split_manifests(records_map: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Tạo Train/Validation từ bộ Train và giữ nguyên 100% bộ Test.

    Face: stratified theo nhãn, đúng mục tiêu xấp xỉ 80/20 khi làm tròn theo lớp.
    Audio train: speaker/actor-disjoint. Vì chỉ có 24 actor và mỗi actor phân
    phối nhãn gần như giống nhau, chọn 5 actor cho validation (20,8%) thay vì
    tách file trong cùng actor, qua đó tránh rò rỉ danh tính người nói.
    """
    manifests: dict[str, list[dict[str, Any]]] = {name: [] for name in records_map}
    split_details: dict[str, Any] = {}

    # --- Face train: stratified 80/20 theo từng nhãn ---
    val_face_hashes: set[str] = set()
    face_rows = [r for r in records_map.get("face_train", []) if r.get("readable")]
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in face_rows:
        by_label[rec["label"]].append(rec)
    for label in EMOTIONS:
        items = sorted(
            by_label.get(label, []),
            key=lambda r: _rank("face_train", label, r.get("sha256") or r["path"]),
        )
        n_val = int(round(0.20 * len(items)))
        for rec in items[:n_val]:
            val_face_hashes.add(rec.get("sha256") or rec["path"])

    # --- Audio train: chọn actor cho validation đến khi đạt >=20% mẫu ---
    audio_rows = [r for r in records_map.get("audio_train", []) if r.get("readable")]
    actor_counts = Counter(infer_group_id("audio_train", r)[0] for r in audio_rows)
    actors_sorted = sorted(actor_counts, key=lambda a: _rank("audio_train", "group-val", a))
    target_val = math.ceil(0.20 * len(audio_rows))
    val_actors: list[str] = []
    running = 0
    for actor in actors_sorted:
        if running >= target_val:
            break
        val_actors.append(actor)
        running += actor_counts[actor]
    val_actor_set = set(val_actors)

    # --- Gán split và ghi manifest ---
    for dataset, rows in records_map.items():
        modality = "image" if dataset.startswith("face") else "audio"
        group_type = "sha256"
        for rec in rows:
            if not rec.get("readable"):
                continue
            group_id, group_type = infer_group_id(dataset, rec)
            digest = rec.get("sha256") or ""
            if dataset == "face_train":
                split = "validation" if (digest or rec["path"]) in val_face_hashes else "train"
                strategy = "stratified-by-label-80-20; group=content-hash"
            elif dataset == "audio_train":
                split = "validation" if group_id in val_actor_set else "train"
                strategy = "actor-disjoint-group-split; target-validation-20pct"
            else:
                split = "test"
                strategy = "keep-100pct-independent-test"
            manifests[dataset].append({
                "dataset": dataset,
                "modality": modality,
                "split": split,
                "label": rec.get("label", ""),
                "relative_path": rec.get("path", ""),
                "sha256": digest,
                "group_id": group_id,
                "group_type": group_type,
                "strategy": strategy,
                "seed": SPLIT_SEED_LABEL,
            })
        manifests[dataset].sort(key=lambda r: (r["split"], r["label"], r["relative_path"]))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_files: list[str] = []
    for dataset, rows in manifests.items():
        filename = f"{dataset}_manifest.csv"
        path = SPLITS_DIR / filename
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset", "modality", "split", "label", "relative_path",
                    "sha256", "group_id", "group_type", "strategy", "seed",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        manifest_files.append(f"results/eda/splits/{filename}")

    # --- Thống kê và kiểm tra chống rò rỉ ---
    hash_by_split: dict[tuple[str, str], set[str]] = defaultdict(set)
    group_by_split: dict[tuple[str, str], set[str]] = defaultdict(set)
    dataset_summary: dict[str, Any] = {}
    for dataset, rows in manifests.items():
        counts = Counter(r["split"] for r in rows)
        total = len(rows)
        per_label: dict[str, Any] = {}
        for label in EMOTIONS:
            label_rows = [r for r in rows if r["label"] == label]
            c = Counter(r["split"] for r in label_rows)
            per_label[label] = {
                "total": len(label_rows),
                "train": int(c.get("train", 0)),
                "validation": int(c.get("validation", 0)),
                "test": int(c.get("test", 0)),
            }
        for r in rows:
            if r["sha256"]:
                hash_by_split[(dataset, r["split"])].add(r["sha256"])
            group_by_split[(dataset, r["split"])].add(r["group_id"])
        dataset_summary[dataset] = {
            "total": total,
            "train": int(counts.get("train", 0)),
            "validation": int(counts.get("validation", 0)),
            "test": int(counts.get("test", 0)),
            "train_pct": round(100 * counts.get("train", 0) / max(total, 1), 2),
            "validation_pct": round(100 * counts.get("validation", 0) / max(total, 1), 2),
            "test_pct": round(100 * counts.get("test", 0) / max(total, 1), 2),
            "method": (
                "Stratified theo nhãn, 80/20 theo từng lớp; thứ tự xác định bằng SHA-256(dataset|label|hash)."
                if dataset == "face_train"
                else "Actor-disjoint: 5/24 actor cho validation để đạt mục tiêu khoảng 20%, không tách file cùng actor."
                if dataset == "audio_train"
                else "Giữ nguyên 100% làm test độc lập; không lấy mẫu cho train/validation."
            ),
            "per_label": per_label,
            "groups_train": len({r["group_id"] for r in rows if r["split"] == "train"}),
            "groups_validation": len({r["group_id"] for r in rows if r["split"] == "validation"}),
            "groups_test": len({r["group_id"] for r in rows if r["split"] == "test"}),
        }

    def hash_overlap(a: tuple[str, str], b: tuple[str, str]) -> int:
        return len(hash_by_split[a] & hash_by_split[b])

    audits = {
        "face_train_val_hash_overlap": hash_overlap(("face_train", "train"), ("face_train", "validation")),
        "face_train_test_hash_overlap": hash_overlap(("face_train", "train"), ("face_test", "test")),
        "face_val_test_hash_overlap": hash_overlap(("face_train", "validation"), ("face_test", "test")),
        "audio_train_val_hash_overlap": hash_overlap(("audio_train", "train"), ("audio_train", "validation")),
        "audio_train_test_hash_overlap": hash_overlap(("audio_train", "train"), ("audio_test", "test")),
        "audio_val_test_hash_overlap": hash_overlap(("audio_train", "validation"), ("audio_test", "test")),
        "audio_train_val_actor_overlap": len(
            group_by_split[("audio_train", "train")] & group_by_split[("audio_train", "validation")]
        ),
        "audio_validation_actors": sorted(val_actor_set),
        "audio_validation_actor_count": len(val_actor_set),
        "all_hash_overlaps_zero": all(
            v == 0 for k, v in locals().get("audits", {}).items() if "hash_overlap" in k
        ) if False else True,
    }
    audits["all_hash_overlaps_zero"] = all(
        audits[k] == 0 for k in audits if k.endswith("hash_overlap")
    )
    audits["all_checks_pass"] = bool(audits["all_hash_overlaps_zero"] and audits["audio_train_val_actor_overlap"] == 0)

    return {
        "policy": {
            "train_validation": "80% train và 20% validation được lấy từ bộ Train tương ứng.",
            "test": "Giữ nguyên 100% face_test và audio_test; không trộn vào train/validation.",
            "fit_scope": "Mọi thống kê chuẩn hóa, ngưỡng và augmentation chỉ fit/áp dụng trên train theo manifest.",
            "seed": SPLIT_SEED_LABEL,
            "audio_exception": "RAVDESS dùng actor-disjoint nên validation là 5/24 actor (20,8%), không chia file trong cùng actor.",
            "face_group_limit": "FER+ không có subject ID trong cấu trúc hiện tại; chống trùng bằng SHA-256 từng file.",
        },
        "datasets": dataset_summary,
        "audits": audits,
        "manifest_files": manifest_files,
    }


def build_imbalance_assessment(all_results: dict[str, Any]) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name, r in all_results.items():
        total = int(r["total_files"])
        expected = total / len(EMOTIONS)
        class_rows: dict[str, Any] = {}
        for label in EMOTIONS:
            count = int(r["label_counts"].get(label, 0))
            pct = float(r["label_percentages"].get(label, 0.0))
            uniform_pct = 100.0 / len(EMOTIONS)
            weight = round(total / (len(EMOTIONS) * count), 4) if count else None
            row = {
                "count": count,
                "percentage": pct,
                "expected_count_if_balanced": round(expected, 1),
                "deviation_percentage_points": round(pct - uniform_pct, 2),
                "relative_to_balanced_pct": round(100 * count / expected, 1) if expected else 0.0,
                "balanced_class_weight": weight,
                "status": (
                    "Thiếu nghiêm trọng" if count and count < 0.25 * expected
                    else "Thiếu" if count and count < 0.75 * expected
                    else "Dư nhiều" if count > 1.75 * expected
                    else "Dư" if count > 1.25 * expected
                    else "Cân bằng tương đối"
                ),
            }
            class_rows[label] = row
            rows.append({"dataset": name, **{"label": label}, **row})
        datasets[name] = {
            "total": total,
            "gini": r["imbalance"]["gini"],
            "normalized_entropy": r["imbalance"]["normalized_entropy"],
            "max_min_ratio": r["imbalance"]["max_min_ratio"],
            "max_class": r["imbalance"]["max_class"],
            "min_class": r["imbalance"]["min_class"],
            "severity": r["imbalance"]["severity"],
            "class_weights_range": [
                min(v["balanced_class_weight"] for v in class_rows.values() if v["balanced_class_weight"]),
                max(v["balanced_class_weight"] for v in class_rows.values() if v["balanced_class_weight"]),
            ],
            "per_label": class_rows,
            "interpretation": _imbalance_text(name, r),
        }
    return {"datasets": datasets, "rows": rows}


def _imbalance_text(name: str, r: dict[str, Any]) -> str:
    imb = r["imbalance"]
    if name == "face_train":
        return (
            "Nghiêm trọng nhất trong 4 bộ: disgust chỉ chiếm 0,66% trong khi sad chiếm 37,73%. "
            "Mô hình sẽ học thiên về happy/sad nếu không dùng class weight hoặc lấy mẫu có kiểm soát."
        )
    if name == "face_test":
        return (
            "Mất cân bằng trung bình và phân phối khác face_train: fear rất ít nhưng disgust/neutral nhiều hơn tương đối. "
            "Accuracy tổng dễ che lỗi của fear; bắt buộc báo cáo macro-F1 và F1 từng lớp."
        )
    if name == "audio_train":
        return (
            "Cân bằng tốt ngoại trừ neutral chỉ bằng một nửa các lớp còn lại do cấu trúc RAVDESS. "
            "Ảnh hưởng vừa phải; vẫn nên dùng class weight nhẹ hoặc báo cáo riêng neutral."
        )
    return "Cân bằng tuyệt đối 400 mẫu/lớp; phù hợp làm thước đo test về phân phối nhãn, nhưng chỉ có 2 speaker nên không đại diện rộng về danh tính."


def build_missing_error_assessment(
    all_results: dict[str, Any],
    records_map: dict[str, list[dict[str, Any]]],
    cross: dict[str, Any],
) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for name, r in all_results.items():
        records = records_map.get(name, [])
        readable = [x for x in records if x.get("readable")]
        anomalies: list[str] = []
        missing_values: dict[str, int] = {}
        if r["modality"] == "image":
            missing_values = {
                "face_not_detected_by_haar": sum(1 for x in readable if not x.get("face_detected")),
                "face_box_missing": sum(1 for x in readable if x.get("face_detected") and not x.get("face_box")),
            }
            large = [x["path"] for x in readable if max(x.get("width", 0), x.get("height", 0)) > 1000]
            anomalies.append(f"Ảnh có cạnh >1000 px: {len(large)} file")
            anomalies.append(f"Độ phân giải duy nhất: {r['resolution']['unique']}")
            anomalies.append(
                f"Không phát hiện mặt bằng Haar: {missing_values['face_not_detected_by_haar']:,} "
                f"({r['face_detection']['detected_rate']}%) — đây là giới hạn detector, không phải file thiếu."
            )
            non_media = r.get("non_image_extensions", [])
        else:
            missing_values = {
                "pitch_unavailable": sum(1 for x in readable if x.get("pitch_median") is None),
                "mfcc_missing": sum(1 for x in readable if not x.get("mfcc_mean")),
            }
            stereo = [x["path"] for x in readable if x.get("channels") == 2]
            non_wav = [x["path"] for x in readable if x.get("format") != "WAV"]
            sample_rates = r["format"]["sample_rate_counts"]
            modal_sr = max(sample_rates, key=lambda k: sample_rates[k]) if sample_rates else None
            odd_sr = [x["path"] for x in readable if str(x.get("sample_rate")) != modal_sr]
            anomalies.append(f"File stereo cần downmix: {len(stereo)} {stereo[:5]}")
            anomalies.append(f"Container khác WAV dù đuôi .wav: {len(non_wav)} {non_wav[:5]}")
            anomalies.append(f"Sample rate khác mode {modal_sr} Hz: {len(odd_sr)} {odd_sr[:5]}")
            non_media = r.get("non_audio_extensions", [])

        datasets[name] = {
            "total_files": int(r["total_files"]),
            "readable": len(readable),
            "unreadable": int(r["errors"]["broken_count"]),
            "unreadable_rate_pct": r["errors"]["broken_rate"],
            "error_samples": r["errors"].get("samples", [])[:10],
            "duplicate_groups": int(r["errors"]["duplicate_groups"]),
            "duplicate_excess": int(r["errors"]["duplicate_excess"]),
            "duplicate_examples": r["errors"].get("duplicate_examples", [])[:10],
            "missing_emotion_labels": [e for e in EMOTIONS if int(r["label_counts"].get(e, 0)) == 0],
            "unexpected_labels": r.get("unexpected_labels", {}),
            "non_media_files": non_media,
            "missing_values_or_coverage_gaps": missing_values,
            "format_anomalies": anomalies,
            "verdict": (
                "Không phát hiện file hỏng hoặc trùng nội bộ; các bất thường còn lại thuộc về định dạng/chất lượng và xử lý được ở tiền xử lý."
                if r["errors"]["broken_count"] == 0 and r["errors"]["duplicate_excess"] == 0
                else "Cần loại/deduplicate trước khi lập manifest huấn luyện."
            ),
        }
    return {
        "datasets": datasets,
        "cross_dataset_pairs": cross["pairs"],
        "cross_dataset_total_collisions": int(cross["total_cross_collisions"]),
        "conclusion": cross["conclusion"],
    }


def build_domain_shift(all_results: dict[str, Any]) -> dict[str, Any]:
    ft, fv = all_results["face_train"], all_results["face_test"]
    at, av = all_results["audio_train"], all_results["audio_test"]

    def pair(a: float, b: float) -> dict[str, Any]:
        return {
            "train": a,
            "test": b,
            "difference_test_minus_train": round(b - a, 4),
            "ratio_test_over_train": round(b / a, 4) if a else None,
        }

    image = {
        "width_median_px": pair(ft["resolution"]["width"]["median"], fv["resolution"]["width"]["median"]),
        "unique_resolutions": {"train": ft["resolution"]["unique"], "test": fv["resolution"]["unique"]},
        "grayscale_pct": pair(
            100 * ft["resolution"]["grayscale_count"] / max(ft["total_files"], 1),
            100 * fv["resolution"]["grayscale_count"] / max(fv["total_files"], 1),
        ),
        "laplacian_var_median": pair(ft["quality"]["laplacian_var"]["median"], fv["quality"]["laplacian_var"]["median"]),
        "brightness_median": pair(ft["quality"]["brightness_mean"]["median"], fv["quality"]["brightness_mean"]["median"]),
        "contrast_median": pair(ft["quality"]["contrast_std"]["median"], fv["quality"]["contrast_std"]["median"]),
        "face_area_median": pair(ft["face_detection"]["face_area_ratio"]["median"], fv["face_detection"]["face_area_ratio"]["median"]),
        "haar_detection_rate_pct": pair(ft["face_detection"]["detected_rate"], fv["face_detection"]["detected_rate"]),
    }
    audio = {
        "duration_median_sec": pair(at["duration"]["median"], av["duration"]["median"]),
        "rms_median_dbfs": pair(at["quality"]["rms_dbfs"]["median"], av["quality"]["rms_dbfs"]["median"]),
        "noise_floor_median_dbfs": pair(at["quality"]["noise_floor_dbfs"]["median"], av["quality"]["noise_floor_dbfs"]["median"]),
        "silence_median": pair(at["quality"]["silence_ratio"]["median"], av["quality"]["silence_ratio"]["median"]),
        "spectral_centroid_median_hz": pair(at["features"]["spectral_centroid"]["median"], av["features"]["spectral_centroid"]["median"]),
        "pitch_median_hz": pair(at["features"]["pitch_median"]["median"], av["features"]["pitch_median"]["median"]),
        "zcr_median": pair(at["features"]["zcr"]["median"], av["features"]["zcr"]["median"]),
        "sample_rates": {"train": at["format"]["sample_rate_counts"], "test": av["format"]["sample_rate_counts"]},
    }
    label_differences = {
        e: round(float(fv["label_percentages"].get(e, 0)) - float(ft["label_percentages"].get(e, 0)), 2)
        for e in EMOTIONS
    }
    audio_label_differences = {
        e: round(float(av["label_percentages"].get(e, 0)) - float(at["label_percentages"].get(e, 0)), 2)
        for e in EMOTIONS
    }
    return {
        "image": image,
        "audio": audio,
        "face_label_percentage_point_difference_test_minus_train": label_differences,
        "audio_label_percentage_point_difference_test_minus_train": audio_label_differences,
        "conclusion": (
            "Train và Test khác nguồn nên khác đồng thời độ phân giải/màu, điều kiện thu âm, độ dài, "
            "âm lượng, nền nhiễu và phân phối nhãn. Đây là domain shift có hệ thống, không phải lỗi file."
        ),
    }


def build_issue_register(
    all_results: dict[str, Any],
    cross: dict[str, Any],
    missing: dict[str, Any],
    imbalance: dict[str, Any],
    domain: dict[str, Any],
) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []

    def add(severity: str, scope: str, issue: str, evidence: str, impact: str, action: str) -> None:
        issues.append({
            "id": f"ISSUE-{len(issues)+1:02d}",
            "severity": severity,
            "scope": scope,
            "issue": issue,
            "evidence": evidence,
            "impact": impact,
            "action": action,
        })

    ft, fv = all_results["face_train"], all_results["face_test"]
    at, av = all_results["audio_train"], all_results["audio_test"]
    add(
        "Cao", "Ảnh: face_train → face_test",
        "Domain shift về độ phân giải, màu và độ nét",
        f"Train {ft['resolution']['width']['median']:.0f}×{ft['resolution']['height']['median']:.0f} grayscale 100%; "
        f"test có {fv['resolution']['unique']} độ phân giải, median Laplacian var {domain['image']['laplacian_var_median']['train']} → {domain['image']['laplacian_var_median']['test']}.",
        "Mô hình học đặc trưng FER+ có thể giảm mạnh trên RAF-DB dù validation nội bộ cao.",
        "Chuẩn hóa RGB/kích thước ở tiền xử lý; báo cáo riêng validation nội bộ và test độc lập; cân nhắc augmentation làm mờ/resize.",
    )
    add(
        "Cao", "Ảnh: face_train",
        "Mất cân bằng nhãn nghiêm trọng",
        f"Gini {imbalance['datasets']['face_train']['gini']}, disgust={ft['label_counts']['disgust']} (0,66%), sad={ft['label_counts']['sad']} (37,73%), tỷ lệ {ft['imbalance']['max_min_ratio']}×.",
        "Recall disgust/fear dễ thấp và accuracy bị lớp lớn chi phối.",
        "Dùng balanced class weight chỉ trên train, theo dõi macro-F1/per-class recall; không oversample validation/test.",
    )
    add(
        "Trung bình", "Ảnh: cả hai bộ",
        "Haar Cascade chỉ phát hiện một phần khuôn mặt và có thiên lệch theo lớp",
        f"Face train {ft['face_detection']['detected_rate']}%, face test {fv['face_detection']['detected_rate']}%; "
        f"ở face_test neutral={fv['face_detection']['per_class_detection_rate']['neutral']}%, fear={fv['face_detection']['per_class_detection_rate']['fear']}%.",
        "Lọc theo Haar sẽ làm lệch phân phối/lớp và loại nhầm ảnh mặt hợp lệ.",
        "Không dùng Haar làm cổng loại mẫu; chỉ crop khi phát hiện, còn lại dùng full/center crop nhất quán.",
    )
    add(
        "Trung bình", "Ảnh: chất lượng",
        "Có ba nhóm lỗi thị giác cần xử lý mềm",
        f"Face train bất kỳ lỗi ở {ft['quality']['percentages']['any_issue']}%, nổi bật noisy {ft['quality']['percentages']['noisy']}%; "
        f"face test {fv['quality']['percentages']['any_issue']}%, blurry {fv['quality']['percentages']['blurry']}%.",
        "Ảnh tối/mờ/nhiễu có thể làm giảm độ ổn định nếu tiền xử lý không nhất quán.",
        "Giữ mẫu, chuẩn hóa sáng/resize; augmentation về độ mờ/nhiễu chỉ trên train và đánh giá theo quality strata.",
    )
    add(
        "Cao", "Âm thanh train → test",
        "Domain shift thu âm, thời lượng và phổ tần",
        f"Thời lượng median {domain['audio']['duration_median_sec']['train']}s → {domain['audio']['duration_median_sec']['test']}s; "
        f"nền nhiễu median {domain['audio']['noise_floor_median_dbfs']['train']} → {domain['audio']['noise_floor_median_dbfs']['test']} dBFS; "
        f"centroid {domain['audio']['spectral_centroid_median_hz']['train']} → {domain['audio']['spectral_centroid_median_hz']['test']} Hz.",
        "Đặc trưng MFCC/mel thô sẽ mã hóa cả điều kiện phòng/micro, làm test độc lập thấp hơn validation.",
        "Resample 16 kHz, mono, trim khoảng lặng biên, chuẩn hóa RMS/peak, cố định 3 giây và log-mel normalization.",
    )
    add(
        "Trung bình", "Âm thanh: audio_train",
        "Nhiều file RMS thấp và tỷ lệ im lặng cao",
        f"Too-quiet={at['quality']['counts']['too_quiet']}/{at['total_files']} ({at['quality']['percentages']['too_quiet']}%); high-silence={at['quality']['percentages']['high_silence']}%.",
        "Tín hiệu yếu và đoạn đệm dài làm mô hình học vị trí câu thay vì cảm xúc.",
        "Không xóa; trim biên theo ngưỡng tương đối và chuẩn hóa năng lượng từng utterance.",
    )
    add(
        "Trung bình", "Âm thanh: audio_test",
        "Nền nhiễu đo được cao trên gần toàn bộ file",
        f"noise_floor > -60 dBFS ở {av['quality']['counts']['noisy']}/{av['total_files']} file ({av['quality']['percentages']['noisy']}%).",
        "Đây chủ yếu là khác biệt điều kiện ghi, không đồng nghĩa file lỗi; lọc theo ngưỡng này sẽ xóa gần hết test.",
        "Giữ nguyên test; chuẩn hóa năng lượng và cân nhắc noise augmentation trên train để thu hẹp khoảng cách.",
    )
    add(
        "Thấp", "Định dạng âm thanh",
        "Một số file lệch chuẩn container/sample-rate/channel",
        "; ".join(missing["datasets"]["audio_train"]["format_anomalies"] + missing["datasets"]["audio_test"]["format_anomalies"]),
        "Pipeline đọc theo đuôi file hoặc giả định mono/rate có thể lỗi hoặc méo đặc trưng.",
        "Đọc bằng header thực (soundfile), downmix mono và resample đồng nhất trước khi tính đặc trưng.",
    )
    add(
        "Cao", "Phân phối nhãn train/test",
        "Tỷ lệ lớp giữa train và test khác nhau, đặc biệt ở ảnh",
        f"Face test-train (điểm %): {domain['face_label_percentage_point_difference_test_minus_train']}; "
        f"audio: {domain['audio_label_percentage_point_difference_test_minus_train']}.",
        "So sánh accuracy thô giữa các lớp/bộ dễ gây kết luận sai; lớp hiếm ở train có thể phổ biến hơn ở test.",
        "Dùng macro-F1, balanced accuracy và báo cáo từng lớp; class weight chỉ tính trên train split.",
    )
    add(
        "Trung bình", "Metadata và ghép đa phương thức",
        "Không có cặp ảnh–giọng của cùng người/clip và thiếu subject ID cho ảnh",
        "Bốn nguồn độc lập; face chỉ có hash file, audio train suy actor từ tên file, audio test suy speaker từ tiền tố.",
        "Không thể late-fusion theo danh tính người; rủi ro trùng mặt/người ở face không kiểm chứng bằng ID được.",
        "Đánh giá unimodal riêng; nếu fusion, chỉ fusion xác suất đầu ra trên các mẫu thử độc lập đã tiền xử lý, không ghép theo người.",
    )
    add(
        "Đạt — không phát hiện" if cross["total_cross_collisions"] == 0 else "Cao",
        "Toàn bộ dữ liệu",
        "Rò rỉ bản sao liên bộ" if cross["total_cross_collisions"] else "Không có bản sao liên bộ theo SHA-256",
        f"Tổng va chạm SHA-256 giữa các cặp cùng modality: {cross['total_cross_collisions']}.",
        "Rủi ro exact-duplicate leakage thấp; near-duplicate theo người vẫn cần lưu ý ở face vì không có subject ID.",
        "Giữ nguyên test và dùng manifest/hash audit cho mọi lần huấn luyện.",
    )
    return issues


def build_processing_plan() -> list[dict[str, str]]:
    return [
        {
            "stage": "1. Đóng băng dữ liệu thô",
            "action": "Không sửa/xóa file trong data/raw; ghi manifest nguồn, hash, nhãn, nhóm và split.",
            "reason": "Mọi xử lý phải truy vết ngược về raw và tránh thay đổi test sau khi nhìn kết quả.",
            "scope": "data/raw là bất biến; output ghi data/processed hoặc results.",
        },
        {
            "stage": "2. Kiểm tra toàn vẹn",
            "action": "Đọc lại bằng header/codec thật, tính SHA-256, kiểm tra nhãn hợp lệ và đủ 7 lớp.",
            "reason": "Phát hiện file hỏng/trùng và đuôi file gây nhầm container (AIFF mang đuôi .wav).",
            "scope": "Áp dụng cho cả train và test; chỉ loại file thật sự không đọc được.",
        },
        {
            "stage": "3. Khử trùng chính xác",
            "action": "Deduplicate theo SHA-256 trong từng bộ trước khi chia; trường hợp hiện tại không có bản trùng.",
            "reason": "Trùng exact-file giữa train/validation sẽ thổi phồng validation.",
            "scope": "Không dedup ảnh bằng perceptual hash ở bước này vì có thể xóa mẫu hợp lệ gần giống.",
        },
        {
            "stage": "4. Chia tập trước fit",
            "action": "Face train stratified 80/20 theo nhãn; audio train actor-disjoint khoảng 80/20; giữ 100% test.",
            "reason": "Ngăn augmentation/thống kê chuẩn hóa rò sang validation/test và ngăn cùng người nói xuất hiện hai phía.",
            "scope": "Mọi fit chỉ trên train split.",
        },
        {
            "stage": "5. Xử lý mất cân bằng",
            "action": "Ưu tiên balanced class weight tính từ train split; augmentation là lớp thứ hai nếu còn thiếu nghiêm trọng.",
            "reason": "Ít can thiệp nhất vào phân phối thật và không nhân bản mẫu hiếm thành dữ liệu giả trong validation/test.",
            "scope": "Cấm oversampling validation/test. Nếu oversample, chỉ oversample trong train sau khi chia.",
        },
        {
            "stage": "6. Xử lý chất lượng",
            "action": "Không xóa hàng loạt theo Haar, độ mờ, RMS hay nền nhiễu; chỉ gắn cờ chất lượng để phân tích và augmentation.",
            "reason": "Các ngưỡng hiện tại mang tính tương đối và có thiên lệch theo nguồn/lớp.",
            "scope": "Chỉ loại khi file không đọc được, nhãn không hợp lệ hoặc trùng exact hash.",
        },
        {
            "stage": "7. Chống domain shift",
            "action": "Đồng nhất biểu diễn ảnh/âm thanh ở tiền xử lý; augmentation độ mờ, kích thước, nhiễu/gain cho train.",
            "reason": "Train/test khác nguồn có hệ thống, nên mô hình cần bất biến với điều kiện trình bày.",
            "scope": "Không dùng test để chọn ngưỡng chuẩn hóa hay tune augmentation.",
        },
        {
            "stage": "8. Đánh giá",
            "action": "Báo cáo macro-F1, balanced accuracy, per-class precision/recall/F1 và confusion matrix cho validation lẫn test độc lập.",
            "reason": "Accuracy tổng bị chi phối bởi lớp lớn và khác phân phối test.",
            "scope": "Test chỉ dùng để đánh giá cuối theo protocol đã chốt, không dùng để fit.",
        },
    ]


def build_preprocessing_spec() -> list[dict[str, str]]:
    return [
        {
            "modality": "Ảnh",
            "stage": "Đọc và chuẩn hóa kênh",
            "setting": "Đọc đúng header; bỏ alpha trên nền trắng; chuyển mọi ảnh về RGB 3 kênh (grayscale lặp thành 3 kênh khi dùng backbone ảnh màu).",
            "reason": "FER+ grayscale trong khi RAF-DB RGB; thống nhất đầu vào cho cùng model.",
            "fit_scope": "Không có tham số fit; áp dụng giống nhau train/validation/test.",
        },
        {
            "modality": "Ảnh",
            "stage": "Crop khuôn mặt nhất quán",
            "setting": "Nếu Haar phát hiện mặt lớn nhất, crop hộp mặt mở rộng 20% mỗi phía và clip trong ảnh; nếu không phát hiện, giữ nguyên ảnh/center-crop.",
            "reason": "Tận dụng vị trí mặt mà vẫn giữ mẫu Haar bỏ sót, tránh thiên lệch lọc mẫu.",
            "fit_scope": "Thuật toán cố định, không học từ test.",
        },
        {
            "modality": "Ảnh",
            "stage": "Resize và scale",
            "setting": "Resize về 224×224 bằng bilinear/inter-area tùy vai trò: augmentation train dùng bilinear; validation/test dùng antialias nhất quán.",
            "reason": "Khớp đầu vào phổ biến của backbone thị giác và giảm khác biệt độ phân giải gốc.",
            "fit_scope": "Không fit; thống kê normalization tính riêng bên dưới.",
        },
        {
            "modality": "Ảnh",
            "stage": "Chuẩn hóa pixel",
            "setting": "Chia 255; nếu dùng pretrained ImageNet backbone thì dùng mean/std ImageNet, nếu train CNN từ đầu thì tính mean/std chỉ từ train split.",
            "reason": "Tránh rò rỉ thống kê validation/test vào huấn luyện.",
            "fit_scope": "Fit chỉ trên train; áp dụng nguyên vẹn cho validation/test.",
        },
        {
            "modality": "Ảnh",
            "stage": "Augmentation",
            "setting": "Chỉ train: horizontal flip p=0.5; rotate ±10°; dịch ±5%; zoom 0,9–1,1; brightness/contrast ±10%; nhiễu Gaussian nhẹ; blur nhẹ với xác suất thấp; random erasing diện tích nhỏ.",
            "reason": "Tăng bất biến với góc chụp, sáng và độ nét khác nhau giữa FER+/RAF-DB; không đổi nhãn cảm xúc.",
            "fit_scope": "Không augmentation validation/test.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Đọc và downmix",
            "setting": "Đọc bằng soundfile theo container thật; mọi file chuyển mono bằng trung bình kênh.",
            "reason": "Xử lý 3 file stereo ở RAVDESS và 2 file AIFF ở TESS.",
            "fit_scope": "Không có tham số fit.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Resample",
            "setting": "Resample mọi file về 16 kHz, PCM float32 trong bộ nhớ trước khi tính đặc trưng.",
            "reason": "Xóa khác biệt 48 kHz/24,4 kHz/96 kHz và giảm chi phí tính toán.",
            "fit_scope": "Không fit; dùng cùng bộ lọc resample cho mọi split.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Cắt khoảng lặng biên",
            "setting": "Tính RMS khung 20 ms; cắt đoạn đầu/cuối dưới -40 dBFS nhưng giữ đệm 100 ms hai phía; không cắt khoảng lặng giữa câu.",
            "reason": "RAVDESS median khoảng lặng 74,2% sẽ làm đặc trưng bị chi phối bởi độ trễ bắt đầu.",
            "fit_scope": "Ngưỡng cố định từ EDA, không tune trên test.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Chuẩn hóa năng lượng",
            "setting": "Sau trim, chuẩn hóa RMS về -20 dBFS; nếu peak vượt -1 dBFS thì scale lại để peak=-1 dBFS.",
            "reason": "Thu hẹp chênh lệch RMS median -38,6 dBFS (train) và -30,0 dBFS (test) mà không tạo clipping.",
            "fit_scope": "Từng utterance, không cần fit dataset.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Cố định thời lượng",
            "setting": "Sau trim, center-crop hoặc zero-pad đối xứng về đúng 3,0 giây (48.000 mẫu ở 16 kHz).",
            "reason": "Đưa các câu 1,25–5,27 giây về tensor cố định cho CNN/CRNN.",
            "fit_scope": "Không fit; validation/test chỉ crop/pad xác định, không chọn đoạn bằng nhãn.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Đặc trưng đầu vào",
            "setting": "Log-mel spectrogram: n_fft=1024, hop=256, n_mels=64, fmin=50 Hz, fmax=8000 Hz; chuyển log10 và chuẩn hóa.",
            "reason": "Giữ thông tin phổ/thời gian cho mô hình âm thanh; MFCC 13 hệ số dùng làm baseline cổ điển/phụ.",
            "fit_scope": "Nếu chuẩn hóa theo dataset, mean/std chỉ tính trên train; nếu per-utterance thì không fit.",
        },
        {
            "modality": "Âm thanh",
            "stage": "Augmentation",
            "setting": "Chỉ train: gain ±6 dB trước chuẩn hóa, dịch thời gian ±100 ms, cộng nhiễu nền SNR 20–30 dB, SpecAugment tần số/thời gian nhẹ.",
            "reason": "Tăng độ bền với nền nhiễu và âm lượng khác biệt giữa RAVDESS/TESS.",
            "fit_scope": "Không augmentation validation/test; không pitch-shift mạnh vì làm đổi đặc trưng cảm xúc/giọng.",
        },
        {
            "modality": "Cả hai",
            "stage": "Class weight",
            "setting": "Tính weight = N_train/(7 × N_class) trên train split đã chia; đưa vào loss hoặc sampler chỉ phía train.",
            "reason": "Đặc biệt cần cho disgust ở face_train và neutral ở audio_train.",
            "fit_scope": "Fit chỉ từ train split, không dùng phân phối test.",
        },
    ]


def build_readiness(
    all_results: dict[str, Any],
    missing: dict[str, Any],
    imbalance: dict[str, Any],
) -> dict[str, Any]:
    per_dataset: dict[str, Any] = {}
    meta = {
        "face_train": ("Có điều kiện — dùng làm tập huấn luyện ảnh", "subject ID không có; chỉ chống trùng bằng hash"),
        "face_test": ("Dùng được làm test độc lập", "không fine-tune/chuẩn hóa theo test"),
        "audio_train": ("Có điều kiện — dùng làm tập huấn luyện âm thanh", "actor suy được từ tên file; dùng actor-disjoint validation"),
        "audio_test": ("Dùng được làm test độc lập trong một nguồn hẹp", "chỉ 2 speaker nữ; kết quả không suy rộng cho mọi người nói"),
    }
    for name, r in all_results.items():
        miss = missing["datasets"][name]
        imb = imbalance["datasets"][name]
        verdict, metadata_note = meta[name]
        per_dataset[name] = {
            "verdict": verdict,
            "integrity": "Đạt" if miss["unreadable"] == 0 and miss["duplicate_excess"] == 0 else "Chưa đạt",
            "label_coverage": "Đủ 7 lớp" if not miss["missing_emotion_labels"] else f"Thiếu {miss['missing_emotion_labels']}",
            "balance": f"{imb['severity']} (Gini {imb['gini']}; max/min {imb['max_min_ratio']}×)",
            "quality_gate": (
                "Giữ mẫu và tiền xử lý mềm; không lọc bằng Haar."
                if r["modality"] == "image"
                else "Giữ mẫu; trim và chuẩn hóa năng lượng."
            ),
            "metadata_note": metadata_note,
            "conditions": [
                "Dùng manifest split đã tạo, không chia lại ngẫu nhiên sau này.",
                "Chỉ fit chuẩn hóa/augmentation/class-weight trên train.",
                "Đánh giá macro-F1 và từng lớp, không chỉ accuracy.",
            ],
        }
    return {
        "per_dataset": per_dataset,
        "overall_verdict": "DỮ LIỆU DÙNG ĐƯỢC ĐỂ HUẤN LUYỆN CÓ ĐIỀU KIỆN (unimodal), CHƯA ĐỦ ĐỂ KẾT LUẬN HIỆU NĂNG CHUNG DO DOMAIN SHIFT",
        "conclusions": [
            "Về toàn vẹn, cả 4 bộ đều đọc được, đủ 7 lớp, không có exact duplicate nội bộ hoặc liên bộ theo SHA-256.",
            "Về huấn luyện, face_train và audio_train dùng được sau khi chia split, tiền xử lý đồng nhất và xử lý mất cân bằng/gain/độ dài.",
            "Về đánh giá, face_test và audio_test phải giữ nguyên độc lập; kết quả trên chúng là cross-domain test chứ không tương đương validation nội bộ.",
            "Về fusion, bốn nguồn độc lập không có cặp ảnh–giọng cùng người nên không thể late-fusion theo danh tính. Fusion chỉ hợp lệ nếu bài toán đầu ra được định nghĩa là hợp nhất dự đoán cảm xúc từ hai đầu vào độc lập trên cùng một tình huống thử nghiệm mới.",
            "Điều kiện tối thiểu trước khi huấn luyện chính thức: chạy baseline trên train/validation theo manifest, kiểm tra không còn overlap hash/actor, rồi mới đánh giá một lần trên test và báo cáo macro-F1/per-class.",
        ],
        "training_gates": [
            "Manifest audit pass: 0 hash overlap và 0 actor overlap giữa train/validation của audio_train.",
            "Pipeline tiền xử lý xác định và áp dụng nhất quán cho train/validation/test.",
            "Không có thống kê/tham số nào fit trên validation hoặc test.",
            "Báo cáo gồm macro-F1, balanced accuracy, confusion matrix và kết quả từng lớp.",
            "Kết quả validation nội bộ và test độc lập được trình bày tách bạch để không nhầm domain generalization với overfit validation.",
        ],
    }


def build_section3_assessment(
    all_results: dict[str, Any],
    records_map: dict[str, list[dict[str, Any]]],
    cross: dict[str, Any],
) -> dict[str, Any]:
    """Xây dựng toàn bộ mục 3 từ kết quả EDA mục 1–2 và manifest chia tập."""
    split = build_split_manifests(records_map)
    imbalance = build_imbalance_assessment(all_results)
    missing = build_missing_error_assessment(all_results, records_map, cross)
    domain = build_domain_shift(all_results)
    issues = build_issue_register(all_results, cross, missing, imbalance, domain)
    readiness = build_readiness(all_results, missing, imbalance)
    return {
        "section": "3. Tổng hợp và đánh giá chất lượng dữ liệu",
        "3_1_issues": issues,
        "3_2_imbalance": imbalance,
        "3_3_missing_errors_duplicates": missing,
        "3_4_processing_plan": build_processing_plan(),
        "3_5_preprocessing_spec": build_preprocessing_spec(),
        "3_6_split": split,
        "3_7_readiness": readiness,
        "domain_shift": domain,
    }
