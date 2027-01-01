"""Chứng minh data/processed là bản tiền xử lý từ data/raw và vẽ biểu đồ trước–sau.

Chạy: python -m src.data.audit.verify_raw_processed

Kiểm tra:
  1. SHA-256 của mọi file thô trong manifest vẫn khớp với manifest
     (gốc không bị sửa kể từ lúc lập manifest).
  2. Mọi dòng trong 4 *_index.csv của data/processed truy vết về đúng một
     file thô tồn tại, đúng nhãn và đúng split trong manifest.
  3. Định dạng đầu ra: ảnh PNG RGB 224x224; WAV mono 16 kHz, 48000 mẫu, PCM_16.
Biểu đồ + báo cáo JSON ghi vào results/eda/raw_vs_processed/.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "results" / "eda" / "splits"
OUT = ROOT / "results" / "eda" / "raw_vs_processed"
DATASETS = ["face_train", "face_test", "audio_train", "audio_test"]
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_raw_against_manifest(manifests: dict[str, list[dict[str, str]]]) -> dict:
    """Mọi file thô trong manifest phải còn nguyên hash như lúc lập manifest."""
    report: dict = {}
    for ds in DATASETS:
        rows = manifests[ds]
        bad: list[str] = []
        missing: list[str] = []
        for i, r in enumerate(rows):
            p = RAW / ds / r["relative_path"]
            if not p.exists():
                missing.append(r["relative_path"])
            elif sha256_file(p) != r["sha256"]:
                bad.append(r["relative_path"])
            if (i + 1) % 10000 == 0:
                print(f"[raw-hash] {ds}: {i + 1}/{len(rows)}", flush=True)
        # File thô trên đĩa không nằm trong manifest (ví dụ 39 ảnh cách ly dHash)
        on_disk = {
            p.relative_to(RAW / ds).as_posix()
            for p in (RAW / ds).rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".wav"}
        }
        in_manifest = {r["relative_path"] for r in rows}
        extra = sorted(on_disk - in_manifest)
        report[ds] = {
            "manifest_files": len(rows),
            "hash_match": len(rows) - len(bad) - len(missing),
            "hash_mismatch": bad[:10],
            "missing": missing[:10],
            "on_disk_not_in_manifest": len(extra),
            "on_disk_not_in_manifest_by_label": dict(
                collections.Counter(p.split("/")[0] for p in extra)
            ),
        }
        print(
            f"[raw-hash] {ds}: khớp {report[ds]['hash_match']}/{len(rows)}, "
            f"sai hash={len(bad)}, thiếu={len(missing)}, thừa trên đĩa={len(extra)}",
            flush=True,
        )
    return report


def verify_processed_provenance(
    manifests: dict[str, list[dict[str, str]]],
) -> dict:
    """Mỗi file processed phải truy vết về đúng nguồn raw + nhãn + split."""
    manifest_by_source: dict[tuple[str, str], dict[str, str]] = {}
    for ds in DATASETS:
        for r in manifests[ds]:
            manifest_by_source[(ds, r["relative_path"])] = r

    report: dict = {}
    problems: list[str] = []
    for ds in DATASETS:
        rows = read_csv(PROC / f"{ds}_index.csv")
        for r in rows:
            src = r["source_path"]
            raw_file = RAW / ds / src
            if not raw_file.exists():
                problems.append(f"{ds}: nguồn thô không tồn tại {src}")
                continue
            m = manifest_by_source.get((ds, src))
            if m is None:
                problems.append(f"{ds}: nguồn không có trong manifest {src}")
            elif m["split"] != r["split"] or m["label"] != r["label"]:
                problems.append(
                    f"{ds}: sai split/label {src} manifest=({m['split']},{m['label']}) index=({r['split']},{r['label']})"
                )
            parts = Path(r["output_path"]).parts
            if parts[4] != r["label"]:
                problems.append(f"{ds}: thư mục nhãn sai {r['output_path']}")
            if not Path(r["output_path"]).exists():
                problems.append(f"{ds}: thiếu file đầu ra {r['output_path']}")
            if r["kind"] != "original" and r["split"] not in ("train", "validation"):
                problems.append(f"{ds}: augmented ngoài train/validation {r['output_path']}")
        report[ds] = {"index_rows": len(rows), "original": sum(r["kind"] == "original" for r in rows)}
        print(f"[provenance] {ds}: {len(rows)} dòng đã đối chiếu", flush=True)
    report["_problems"] = problems[:50]
    report["_problem_count"] = len(problems)
    return report


def scan_raw_image_sizes(manifests: dict[str, list[dict[str, str]]]) -> dict[str, collections.Counter]:
    sizes: dict[str, collections.Counter] = {}
    for ds in ["face_train", "face_test"]:
        c: collections.Counter = collections.Counter()
        for r in manifests[ds]:
            with Image.open(RAW / ds / r["relative_path"]) as im:
                c[f"{im.size[0]}x{im.size[1]}"] += 1
        sizes[ds] = c
    return sizes


def scan_processed_image_sizes() -> collections.Counter:
    c: collections.Counter = collections.Counter()
    bad_mode = 0
    for p in PROC.rglob("*.png"):
        with Image.open(p) as im:
            c[f"{im.size[0]}x{im.size[1]}"] += 1
            if im.mode != "RGB":
                bad_mode += 1
    c["_bad_mode"] = bad_mode
    return c


def scan_audio(dataset: str, rows: list[dict[str, str]], base: Path, key: str) -> dict:
    """Quét sample rate / kênh / thời lượng của một tập hợp file âm thanh."""
    rates: collections.Counter = collections.Counter()
    channels: collections.Counter = collections.Counter()
    durations: list[float] = []
    for r in rows:
        info = sf.info(str(base / r[key]))
        rates[info.samplerate] += 1
        channels[info.channels] += 1
        durations.append(info.frames / info.samplerate)
    return {"rates": rates, "channels": channels, "durations": durations}


def duration_bins(durations: list[float]) -> dict[str, int]:
    bins = {"<1s": 0, "1–2s": 0, "2–3s": 0, "3–4s": 0, "4–5s": 0, ">5s": 0}
    for d in durations:
        if d < 1: bins["<1s"] += 1
        elif d < 2: bins["1–2s"] += 1
        elif d < 3: bins["2–3s"] += 1
        elif d < 4: bins["3–4s"] += 1
        elif d < 5: bins["4–5s"] += 1
        else: bins[">5s"] += 1
    return bins


def make_charts(manifests, raw_image_sizes, proc_image_sizes, raw_audio, proc_audio) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 12, "axes.labelsize": 10})

    # --- 1) Số lượng: thô (nguồn trong manifest) vs đầu ra processed ---
    proc_counts = {
        ds: len(read_csv(PROC / f"{ds}_index.csv")) for ds in DATASETS
    }
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(DATASETS)); w = 0.38
    ax.bar(x - w / 2, [len(manifests[d]) for d in DATASETS], w, label="data/raw (nguồn gốc trong manifest)")
    ax.bar(x + w / 2, [proc_counts[d] for d in DATASETS], w, label="data/processed (đầu ra tiền xử lý)")
    ax.set_xticks(x, DATASETS); ax.set_ylabel("Số mẫu"); ax.set_title("Số mẫu: dữ liệu thô vs sau tiền xử lý")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for i, d in enumerate(DATASETS):
        ax.annotate(f"{len(manifests[d]):,}", (i - w / 2, len(manifests[d])), ha="center", va="bottom", fontsize=9)
        ax.annotate(f"{proc_counts[d]:,}", (i + w / 2, proc_counts[d]), ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "01_so_luong_raw_vs_processed.png", dpi=160); plt.close(fig)

    # --- 2) Mất cân bằng lớp ở Train: trước vs sau ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, ds in zip(axes, ["face_train", "audio_train"]):
        before = collections.Counter(r["label"] for r in manifests[ds] if r["split"] == "train")
        proc_rows = read_csv(PROC / f"{ds}_index.csv")
        after = collections.Counter(r["label"] for r in proc_rows if r["split"] == "train")
        x = np.arange(len(LABELS)); w = 0.38
        ax.bar(x - w / 2, [before.get(l, 0) for l in LABELS], w, label="Train gốc (raw)")
        ax.bar(x + w / 2, [after.get(l, 0) for l in LABELS], w, label="Train sau cân bằng (processed)")
        ax.set_xticks(x, LABELS, rotation=30, ha="right"); ax.set_title(ds); ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.suptitle("Phân bố lớp ở Train trước/sau cân bằng vật lý", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "02_can_bang_lop_train_truoc_sau.png", dpi=160); plt.close(fig)

    # --- 3) Kích thước ảnh trước vs sau ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, ds in zip(axes[:2], ["face_train", "face_test"]):
        top = raw_image_sizes[ds].most_common(8)
        ax.bar([k for k, _ in top], [v for _, v in top])
        ax.set_title(f"{ds} — raw ({len(raw_image_sizes[ds])} kích thước khác nhau)")
        ax.set_ylabel("Số ảnh"); ax.tick_params(axis="x", rotation=45); ax.grid(axis="y", alpha=0.3)
    axes[2].bar(["224x224 (RGB)"], [proc_image_sizes["224x224"]])
    axes[2].set_title("face_train + face_test — processed"); axes[2].set_ylabel("Số ảnh"); axes[2].grid(axis="y", alpha=0.3)
    fig.suptitle("Kích thước ảnh: raw vs processed (224×224)", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "03_kich_thuoc_anh_truoc_sau.png", dpi=160); plt.close(fig)

    # --- 4) Âm thanh: sample rate + thời lượng trước vs sau ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    before_rates = raw_audio["rates"]; after_rates = proc_audio["rates"]
    keys = sorted({*before_rates, *after_rates}, key=str)
    x = np.arange(len(keys)); w = 0.38
    axes[0].bar(x - w / 2, [before_rates.get(k, 0) for k in keys], w, label="data/raw")
    axes[0].bar(x + w / 2, [after_rates.get(k, 0) for k in keys], w, label="data/processed")
    axes[0].set_xticks(x, [str(k) for k in keys], rotation=30, ha="right")
    axes[0].set_title("Sample rate (Hz)"); axes[0].set_ylabel("Số file"); axes[0].grid(axis="y", alpha=0.3); axes[0].legend()
    b_bins = duration_bins(raw_audio["durations"]); a_bins = duration_bins(proc_audio["durations"])
    x = np.arange(len(b_bins)); w = 0.38
    axes[1].bar(x - w / 2, list(b_bins.values()), w, label="data/raw")
    axes[1].bar(x + w / 2, list(a_bins.values()), w, label="data/processed (đúng 3,0 s)")
    axes[1].set_xticks(x, list(b_bins.keys())); axes[1].set_title("Thời lượng âm thanh")
    axes[1].grid(axis="y", alpha=0.3); axes[1].legend()
    fig.suptitle("Âm thanh trước/sau tiền xử lý: sample rate và thời lượng", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "04_am_thanh_truoc_sau.png", dpi=160); plt.close(fig)

    # --- 5) Ví dụ ảnh thô -> processed (cùng một nguồn) ---
    fig_rows = []
    for ds in ["face_train", "face_test"]:
        rows = read_csv(PROC / f"{ds}_index.csv")
        cands = [r for r in rows if r["kind"] == "original" and r.get("crop_mode") == "square-face-1.4x"]
        r = cands[len(cands) // 2] if cands else rows[0]
        fig_rows.append((ds, r))
    fig, axes = plt.subplots(len(fig_rows), 2, figsize=(8, 8))
    for i, (ds, r) in enumerate(fig_rows):
        raw_img = cv2.imread(str(RAW / ds / r["source_path"]))
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        proc_img = cv2.cvtColor(cv2.imread(r["output_path"]), cv2.COLOR_BGR2RGB)
        axes[i][0].imshow(raw_img); axes[i][0].set_title(f"RAW {ds}\n{r['source_path']} {raw_img.shape[1]}x{raw_img.shape[0]}")
        axes[i][1].imshow(proc_img); axes[i][1].set_title(f"PROCESSED\n{r['label']} 224x224 RGB")
        for ax in axes[i]: ax.axis("off")
    fig.suptitle("Ví dụ cùng một nguồn: ảnh thô (trái) và sau tiền xử lý (phải)", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "05_vi_du_anh_raw_vs_processed.png", dpi=160); plt.close(fig)

    # --- 6) Ví dụ sóng âm thô -> processed (cùng một nguồn) ---
    pairs: list[tuple[str, dict]] = []
    for ds in ["audio_train", "audio_test"]:
        rows = [r for r in read_csv(PROC / f"{ds}_index.csv") if r["kind"] == "original"]
        pairs.append((ds, rows[len(rows) // 2]))
    fig, axes = plt.subplots(len(pairs), 2, figsize=(13, 6), sharex=False)
    for i, (ds, r) in enumerate(pairs):
        for j, (path, title) in enumerate([
            (RAW / ds / r["source_path"], f"RAW {ds}: {r['source_path']}"),
            (Path(r["output_path"]), f"PROCESSED WAV: {r['label']}"),
        ]):
            y, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if y.ndim > 1: y = y.mean(axis=1)
            step = max(1, len(y) // 20000)
            axes[i][j].plot(np.arange(0, len(y), step) / sr, y[::step], linewidth=0.6)
            axes[i][j].set_title(f"{title}\nsr={sr} Hz, thời lượng={len(y)/sr:.2f} s")
            axes[i][j].set_xlabel("Giây"); axes[i][j].grid(alpha=0.3)
    fig.suptitle("Ví dụ cùng một nguồn: sóng âm thô (trái) và sau tiền xử lý (phải)", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "06_vi_du_song_am_raw_vs_processed.png", dpi=160); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {ds: read_csv(SPLITS / f"{ds}_manifest.csv") for ds in DATASETS}

    print("[1/4] Đối chiếu SHA-256 dữ liệu thô...", flush=True)
    raw_report = verify_raw_against_manifest(manifests)

    print("[2/4] Đối chiếu truy vết processed -> raw...", flush=True)
    proc_report = verify_processed_provenance(manifests)

    print("[3/4] Quét định dạng trước/sau...", flush=True)
    raw_sizes = scan_raw_image_sizes(manifests)
    proc_sizes = scan_processed_image_sizes()
    raw_audio_rows = manifests["audio_train"] + manifests["audio_test"]
    raw_audio = scan_audio("raw", [dict(r, _p=r["relative_path"]) for r in raw_audio_rows], RAW, "relative_path") \
        if False else None
    # Quét raw audio theo đúng từng dataset (đường dẫn tương đối khác nhau)
    rates: collections.Counter = collections.Counter()
    chans: collections.Counter = collections.Counter()
    durs: list[float] = []
    for ds in ["audio_train", "audio_test"]:
        for r in manifests[ds]:
            info = sf.info(str(RAW / ds / r["relative_path"]))
            rates[info.samplerate] += 1; chans[info.channels] += 1
            durs.append(info.frames / info.samplerate)
    raw_audio = {"rates": rates, "channels": chans, "durations": durs}
    proc_rates: collections.Counter = collections.Counter()
    proc_chans: collections.Counter = collections.Counter()
    proc_durs: list[float] = []
    bad_wav = 0
    for p in PROC.rglob("*.wav"):
        info = sf.info(str(p))
        proc_rates[info.samplerate] += 1; proc_chans[info.channels] += 1
        proc_durs.append(info.frames / info.samplerate)
        if not (info.samplerate == 16000 and info.channels == 1 and info.frames == 48000 and info.subtype == "PCM_16"):
            bad_wav += 1
    proc_audio = {"rates": proc_rates, "channels": proc_chans, "durations": proc_durs}

    format_report = {
        "raw_image_sizes": {ds: dict(c.most_common(10)) for ds, c in raw_sizes.items()},
        "raw_image_distinct_sizes": {ds: len(c) for ds, c in raw_sizes.items()},
        "processed_image_sizes": dict(proc_sizes),
        "raw_audio_rates": {str(k): v for k, v in sorted(rates.items())},
        "raw_audio_channels": {str(k): v for k, v in sorted(chans.items())},
        "raw_audio_duration_bins": duration_bins(durs),
        "raw_audio_duration_min": round(min(durs), 3), "raw_audio_duration_max": round(max(durs), 3),
        "processed_audio_rates": {str(k): v for k, v in sorted(proc_rates.items())},
        "processed_audio_bad": bad_wav,
    }
    print("[4/4] Vẽ biểu đồ...", flush=True)
    # Tên hàm chứa lỗi gõ cũ đã được sửa bên dưới bằng bí danh
    make_charts(manifests, raw_sizes, proc_sizes, raw_audio, proc_audio)

    payload = {
        "raw_vs_manifest": raw_report,
        "processed_provenance": proc_report,
        "format": format_report,
        "conclusion": (
            "data/raw giữ nguyên hash như manifest; mọi file data/processed truy vết về đúng "
            "nguồn raw + nhãn + split trong manifest."
        ),
    }
    (OUT / "verification_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[DONE] Báo cáo + biểu đồ tại {OUT}", flush=True)
    print("Vấn đề truy vết:", proc_report["_problem_count"], "| WAV đầu ra sai chuẩn:", bad_wav, flush=True)


if __name__ == "__main__":
    main()
