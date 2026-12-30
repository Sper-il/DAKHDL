"""Điểm vào pipeline EDA cho 4 bộ dữ liệu thô độc lập.

Chạy: python -m src.data.eda.run_eda
Đặt EDA_NO_CACHE=1 để tính lại toàn bộ đặc trưng (bỏ qua cache).

Cấu trúc module:
  common.py    — cấu hình, hằng số, tiện ích chung
  image_eda.py — Image EDA (1.1 – 1.9)
  audio_eda.py — Audio EDA (2.1 – 2.10)
  plots.py     — toàn bộ biểu đồ (1.8, 2.8, phân phối nhãn)
  summary_assessment.py — mục 3 (3.1–3.7), manifest chia tập 80/20, giữ nguyên Test
  report.py    — báo cáo HTML tự chứa + tóm tắt JSON
"""

from __future__ import annotations

import json
import os
from typing import Any

from .audio_eda import run_audio_eda
from ..common import (
    AUDIO_EXTS,
    CACHE_PATH,
    CASCADE_PATH,
    DATASETS,
    IMAGE_EXTS,
    OUT,
    PLOTS,
    configure_matplotlib,
    cross_dataset_check,
    list_files,
)
from .image_eda import run_image_eda
from .plots import (
    plot_audio_duration,
    plot_audio_features,
    plot_audio_label_percentages,
    plot_audio_quality,
    plot_audio_visualization,
    plot_face_detection,
    plot_image_quality,
    plot_image_resolution,
    plot_image_samples,
    plot_imbalance,
    plot_label_distribution,
    plot_domain_shift,
    plot_mfcc_heatmap,
    plot_split_distribution,
)
from .report import write_outputs
from .summary_assessment import build_section3_assessment


def main() -> None:
    configure_matplotlib()
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    if not CASCADE_PATH.exists():
        raise FileNotFoundError(f"Thiếu Haar cascade: {CASCADE_PATH}")

    max_workers = min(8, max(1, (os.cpu_count() or 4) - 2))
    all_results: dict[str, Any] = {}
    records_map: dict[str, list[dict[str, Any]]] = {}

    # Dùng cache đặc trưng nếu vẫn khớp số lượng file của 4 bộ
    use_cache = os.environ.get("EDA_NO_CACHE") != "1" and CACHE_PATH.exists()
    if use_cache:
        try:
            cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            expected = {
                name: len(list_files(cfg["dir"], IMAGE_EXTS if cfg["modality"] == "image" else AUDIO_EXTS)[0])
                for name, cfg in DATASETS.items()
            }
            if all(len(cached.get("records_map", {}).get(name, [])) == cnt for name, cnt in expected.items()):
                records_map = cached["records_map"]
                all_results = cached["all_results"]
                print("[EDA] Dùng cache đặc trưng đã tính ...", flush=True)
            else:
                use_cache = False
        except Exception:  # noqa: BLE001
            use_cache = False

    if not use_cache:
        for name, cfg in DATASETS.items():
            print(f"[EDA] Đang phân tích {name} ...", flush=True)
            if cfg["modality"] == "image":
                res, records = run_image_eda(name, cfg["dir"], max_workers)
            else:
                res, records = run_audio_eda(name, cfg["dir"], max_workers)
            all_results[name] = res
            records_map[name] = records
            print(
                f"       xong: {res['total_files']:,} mẫu, lỗi {res['errors']['broken_count']}, "
                f"trùng {res['errors']['duplicate_excess']}",
                flush=True,
            )
        CACHE_PATH.write_text(
            json.dumps({"all_results": all_results, "records_map": records_map}, ensure_ascii=False),
            encoding="utf-8",
        )

    image_results = {k: v for k, v in all_results.items() if v["modality"] == "image"}
    audio_results = {k: v for k, v in all_results.items() if v["modality"] == "audio"}

    cross = cross_dataset_check(records_map)
    for pair_key, info in cross["pairs"].items():
        if info["count"] > 0:
            a, b = pair_key.split("__vs__")
            for name in (a, b):
                all_results[name]["errors"]["cross_dataset_hash_collisions"][b if name == a else a] = info["examples"]

    # Nếu dùng cache cũ chưa có chỉ số nền nhiễu, tính bổ sung từ bản ghi thô
    for name, r in audio_results.items():
        if "noisy" not in r["quality"]["counts"]:
            from ..common import AUDIO_NOISE_FLOOR_DBFS, AUDIO_NOISE_FRAME_RATIO

            for rec in records_map[name]:
                if rec["readable"]:
                    n_low = max(1, int(round(AUDIO_NOISE_FRAME_RATIO * max(int(0.02 * rec["sample_rate"]), 16))))
                    nf = rec.get("noise_floor_dbfs")
                    if nf is None:
                        import soundfile as sf
                        import numpy as np

                        y, sr = sf.read(str(DATASETS[name]["dir"] / rec["path"]), dtype="float32")
                        win = max(int(0.02 * sr), 16)
                        frames = y[: (len(y) // win) * win].reshape(-1, win)
                        db = 20 * np.log10(np.maximum(np.sqrt(np.mean(frames.astype("float64") ** 2, axis=1)), 1e-12))
                        nf = round(float(np.mean(np.sort(db)[:n_low])), 3)
                        rec["noise_floor_dbfs"] = nf
                    rec["noisy"] = bool(nf > AUDIO_NOISE_FLOOR_DBFS)
            from .audio_eda import aggregate_audio_eda

            all_results[name] = aggregate_audio_eda(name, DATASETS[name]["dir"], records_map[name])
            CACHE_PATH.write_text(
                json.dumps({"all_results": all_results, "records_map": records_map}, ensure_ascii=False),
                encoding="utf-8",
            )

    print("[EDA] Đang tổng hợp mục 3 (3.1–3.7) và lập manifest chia tập ...", flush=True)
    section3 = build_section3_assessment(all_results, records_map, cross)

    print("[EDA] Đang vẽ biểu đồ ...", flush=True)
    plot_names = [
        plot_label_distribution(all_results),
        plot_audio_label_percentages(audio_results),
        plot_imbalance(all_results),
        plot_image_resolution(image_results),
        plot_image_quality(image_results),
        plot_face_detection(image_results),
        plot_image_samples(image_results, records_map),
        plot_audio_duration(audio_results, records_map),
        plot_audio_quality(audio_results),
        plot_audio_features(audio_results),
        plot_mfcc_heatmap(audio_results),
        plot_audio_visualization(audio_results, records_map),
        plot_split_distribution(section3),
        plot_domain_shift(section3),
    ]

    write_outputs(all_results, records_map, cross, plot_names, section3=section3)
    print(f"[EDA] Hoàn tất: {OUT / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
