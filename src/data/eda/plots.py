"""Toàn bộ biểu đồ EDA (mục 1.8 và 2.8, cùng biểu đồ phân phối nhãn)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft

from ..common import EMOTIONS, PLOTS, RAW


def save_plot(fig: plt.Figure, name: str) -> str:
    path = PLOTS / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return name


def plot_label_distribution(all_results: dict[str, Any]) -> str:
    names = list(all_results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for ax, mode in zip(axes, ["image", "audio"]):
        selected = [n for n in names if all_results[n]["modality"] == mode]
        x = np.arange(len(EMOTIONS))
        w = 0.8 / max(len(selected), 1)
        for i, name in enumerate(selected):
            vals = [all_results[name]["label_counts"][e] for e in EMOTIONS]
            ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(EMOTIONS, rotation=30, ha="right")
        ax.set_ylabel("Số mẫu")
        ax.set_title("Phân phối nhãn theo lớp cảm xúc — " + ("Image" if mode == "image" else "Audio"))
        ax.legend()
    return save_plot(fig, "01_label_distribution.png")


def plot_audio_label_percentages(audio_results: dict[str, Any]) -> str:
    """Biểu đồ tỷ lệ phần trăm từng lớp cảm xúc riêng cho Audio EDA (2.10)."""
    fig, ax = plt.subplots(figsize=(13, 4.3))
    x = np.arange(len(EMOTIONS))
    names = list(audio_results.keys())
    w = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = [audio_results[name]["label_percentages"][e] for e in EMOTIONS]
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTIONS, rotation=30, ha="right")
    ax.set_ylabel("Tỷ lệ mẫu (%)")
    ax.set_ylim(0, max(
        max(audio_results[n]["label_percentages"].values()) for n in names
    ) * 1.25)
    ax.set_title("Audio EDA 2.10 — Tỷ lệ từng lớp cảm xúc")
    ax.legend()
    return save_plot(fig, "01b_audio_label_percentages.png")


def plot_imbalance(all_results: dict[str, Any]) -> str:
    names = list(all_results.keys())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(names))
    gini = [all_results[n]["imbalance"]["gini"] for n in names]
    ent = [all_results[n]["imbalance"]["normalized_entropy"] for n in names]
    ax.bar(x - 0.2, gini, 0.4, label="Hệ số Gini (mất cân bằng)")
    ax.bar(x + 0.2, ent, 0.4, label="Entropy chuẩn hóa (cân bằng)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1.1)
    ax.set_title("Đánh giá mất cân bằng nhãn")
    ax.legend()
    return save_plot(fig, "02_imbalance.png")


def plot_image_resolution(image_results: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for name, r in image_results.items():
        top = list(r["resolution"]["top"].items())[:8]
        axes[0].bar([k for k, _ in top], [v for _, v in top], label=name)
        ar = list(r["resolution"]["aspect_buckets"])
        axes[1].bar(range(len(ar)), list(r["resolution"]["aspect_buckets"].values()), label=name)
    axes[0].set_title("Độ phân giải phổ biến")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Số ảnh")
    axes[0].legend()
    axes[1].set_title("Phân nhóm tỷ lệ khung hình")
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["< 0.8", "0.8 - 1.2", "> 1.2"], rotation=15)
    axes[1].legend()
    return save_plot(fig, "03_image_resolution.png")


def plot_image_quality(image_results: dict[str, Any]) -> str:
    issues = ["blurry", "noisy", "dark", "bright", "low_contrast"]
    vi = ["Mờ", "Nhiễu", "Thiếu sáng", "Quá sáng", "Tương phản thấp"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(issues))
    w = 0.8 / max(len(image_results), 1)
    for i, (name, r) in enumerate(image_results.items()):
        vals = [r["quality"]["percentages"].get(k, 0.0) for k in issues]
        axes[0].bar(x + i * w - 0.4 + w / 2, vals, w, label=name)
        axes[1].bar(
            [e for e in EMOTIONS],
            [r["quality"]["per_class_issue_rate"][e] for e in EMOTIONS],
            w,
            label=name,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(vi, rotation=20)
    axes[0].set_ylabel("Tỷ lệ ảnh (%)")
    axes[0].set_title("Tỷ lệ lỗi chất lượng ảnh")
    axes[0].legend()
    axes[1].set_xticks(range(len(EMOTIONS)))
    axes[1].set_xticklabels(EMOTIONS, rotation=30, ha="right")
    axes[1].set_ylabel("Tỷ lệ ảnh có vấn đề (%)")
    axes[1].set_title("Chất lượng theo từng lớp cảm xúc")
    axes[1].legend()
    return save_plot(fig, "04_image_quality.png")


def plot_face_detection(image_results: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for name, r in image_results.items():
        fd = r["face_detection"]
        axes[0].bar([e for e in EMOTIONS], [fd["per_class_detection_rate"][e] for e in EMOTIONS], label=name)
        ar = fd["face_area_ratio"]
        if ar:
            axes[1].hist([ar["min"], ar["median"], ar["max"]], bins=3, alpha=0.5, label=name)
    axes[0].set_xticks(range(len(EMOTIONS)))
    axes[0].set_xticklabels(EMOTIONS, rotation=30, ha="right")
    axes[0].set_ylabel("Tỷ lệ phát hiện khuôn mặt (%)")
    axes[0].set_title("Haar Cascade — tỷ lệ phát hiện theo lớp")
    axes[0].legend()
    axes[1].set_title("Tỷ lệ diện tích khuôn mặt (min / median / max)")
    axes[1].set_xlabel("face_area_ratio")
    axes[1].legend()
    return save_plot(fig, "05_face_detection.png")


def plot_image_samples(image_results: dict[str, Any], records_map: dict[str, list[dict[str, Any]]]) -> str:
    names = list(image_results.keys())
    fig, axes = plt.subplots(len(names), len(EMOTIONS), figsize=(16, 2.3 * len(names)))
    if len(names) == 1:
        axes = axes[None, :]
    for row, name in enumerate(names):
        by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records_map[name]:
            if rec["readable"]:
                by_class[rec["label"]].append(rec)
        for col, emo in enumerate(EMOTIONS):
            ax = axes[row, col]
            picks = by_class[emo]
            if picks:
                pick = picks[len(picks) // 2]
                img = cv2.imdecode(np.fromfile(str(RAW / name / pick["path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    box = pick.get("face_box")
                    if box:
                        x, y, w, h = box
                        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor="lime", linewidth=1.5))
                    ax.set_title(f"{emo} (n={len(picks)})", fontsize=9)
            ax.axis("off")
        axes[row, 0].set_ylabel(name, fontsize=10, fontweight="bold")
    fig.suptitle("Ảnh mẫu đại diện theo lớp (khung xanh = Haar Cascade phát hiện)", fontsize=12)
    return save_plot(fig, "06_image_samples.png")


def plot_audio_duration(audio_results: dict[str, Any], records_map: dict[str, list[dict[str, Any]]]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    for name in audio_results:
        vals = [rec["duration"] for rec in records_map[name] if rec["readable"]]
        axes[0].hist(vals, bins=40, alpha=0.6, label=name)
        axes[1].boxplot(vals, tick_labels=[name])
    axes[0].set_title("Phân phối thời lượng")
    axes[0].set_xlabel("Giây")
    axes[0].set_ylabel("Số file")
    axes[0].legend()
    axes[1].set_title("Hộp phân vị thời lượng")
    axes[1].set_ylabel("Giây")
    return save_plot(fig, "07_audio_duration.png")


def plot_audio_quality(audio_results: dict[str, Any]) -> str:
    issues = ["clipping", "noisy", "too_quiet", "too_loud"]
    vi = ["Méo / Clip", "Nền nhiễu cao", "Quá nhỏ", "Quá lớn"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    x = np.arange(len(issues))
    w = 0.8 / max(len(audio_results), 1)
    for i, (name, r) in enumerate(audio_results.items()):
        axes[0].bar(x + i * w - 0.4 + w / 2, [r["quality"]["percentages"].get(k, 0.0) for k in issues], w, label=name)
        s = r["quality"]["silence_ratio"]
        axes[1].bar(i, s["median"], yerr=max(s["max"] - s["median"], 0), capsize=4, width=0.5, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(vi, rotation=15)
    axes[0].set_ylabel("Tỷ lệ file (%)")
    axes[0].set_title("Chất lượng âm thanh")
    axes[0].legend()
    axes[1].set_xticks(range(len(audio_results)))
    axes[1].set_xticklabels(list(audio_results.keys()))
    axes[1].set_ylabel("Tỷ lệ khoảng lặng (< -40 dBFS)")
    axes[1].set_title("Khoảng lặng (median, max)")
    return save_plot(fig, "08_audio_quality.png")


def plot_audio_features(audio_results: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, r in audio_results.items():
        axes[0].bar(name, r["features"]["zcr"]["mean"])
        axes[1].bar(name, r["features"]["spectral_centroid"]["mean"])
        axes[2].bar(name, r["features"]["pitch_median"].get("mean", 0))
    for ax, title in zip(axes, ["Zero Crossing Rate", "Spectral Centroid (Hz)", "Pitch / F0 trung vị (Hz)"]):
        ax.set_title(title)
    return save_plot(fig, "09_audio_features.png")


def plot_mfcc_heatmap(audio_results: dict[str, Any]) -> str:
    fig, axes = plt.subplots(1, len(audio_results), figsize=(5.5 * len(audio_results), 4.0))
    if len(audio_results) == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, audio_results.items()):
        labels = [e for e in EMOTIONS if e in r["features"]["mfcc_mean_by_class"]]
        mat = np.array([
            [r["features"]["mfcc_mean_by_class"][e][f"MFCC{i + 1}"] for i in range(13)]
            for e in labels
        ])
        im = ax.imshow(mat, aspect="auto", cmap="coolwarm")
        ax.set_xticks(range(13))
        ax.set_xticklabels([f"c{i + 1}" for i in range(13)], fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(f"MFCC trung bình — {name}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    return save_plot(fig, "10_mfcc_heatmap.png")


def plot_split_distribution(section3: dict[str, Any]) -> str:
    """Biểu đồ 3.6: số mẫu Train/Validation/Test của từng bộ dữ liệu."""
    datasets = section3["3_6_split"]["datasets"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    names = list(datasets)
    x = np.arange(len(EMOTIONS))
    w = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = [datasets[name]["per_label"][e]["train"] + datasets[name]["per_label"][e]["validation"] + datasets[name]["per_label"][e]["test"] for e in EMOTIONS]
        axes[0].bar(x + i * w - 0.4 + w / 2, vals, width=w, label=name)
    axes[0].set_title("3.6 — Tổng mẫu theo lớp sau khi lập manifest")
    axes[0].set_ylabel("Số mẫu")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(EMOTIONS, rotation=30, ha="right")
    axes[0].legend()

    split_names = ["train", "validation", "test"]
    labels_vi = {"train": "Train", "validation": "Validation", "test": "Test độc lập"}
    colors = {"train": "#2563eb", "validation": "#f59e0b", "test": "#16a34a"}
    for i, name in enumerate(names):
        vals = [datasets[name][s] for s in split_names]
        bottom = 0
        for split, val in zip(split_names, vals):
            axes[1].bar(i, val, bottom=bottom, color=colors[split], label=labels_vi[split] if i == 0 else None)
            if val:
                axes[1].text(i, bottom + val / 2, f"{val:,}", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
            bottom += val
    axes[1].set_title("3.6 — Train 80% / Validation 20% / Test giữ nguyên")
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("Số mẫu")
    axes[1].legend()
    return save_plot(fig, "12_split_distribution.png")


def plot_domain_shift(section3: dict[str, Any]) -> str:
    """Biểu đồ 3.1: domain shift theo các chỉ số trung vị quan trọng."""
    domain = section3["domain_shift"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    image_keys = [
        ("laplacian_var_median", "Laplacian var (ảnh, càng cao càng nét)"),
        ("brightness_median", "Độ sáng trung bình"),
        ("face_area_median", "Diện tích mặt / ảnh"),
        ("haar_detection_rate_pct", "Tỷ lệ Haar phát hiện (%)"),
    ]
    x = np.arange(len(image_keys))
    w = 0.38
    train_vals = [domain["image"][k]["train"] for k, _ in image_keys]
    test_vals = [domain["image"][k]["test"] for k, _ in image_keys]
    axes[0, 0].bar(x - w / 2, train_vals, width=w, label="face_train")
    axes[0, 0].bar(x + w / 2, test_vals, width=w, label="face_test")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([label for _, label in image_keys], rotation=18, ha="right")
    axes[0, 0].set_title("Ảnh: face_train → face_test")
    axes[0, 0].legend()

    audio_keys = [
        ("duration_median_sec", "Thời lượng (s)"),
        ("rms_median_dbfs", "RMS (dBFS)"),
        ("noise_floor_median_dbfs", "Nền nhiễu (dBFS)"),
        ("silence_median", "Tỷ lệ im lặng"),
    ]
    x = np.arange(len(audio_keys))
    # RMS/noise âm, đặt cùng trục để thấy độ lệch DBFS; duration/silence thang khác được tách ở panel dưới.
    axes[0, 1].bar(x[:3] - w / 2, [domain["audio"][k]["train"] for k, _ in audio_keys[:3]], width=w, label="audio_train")
    axes[0, 1].bar(x[:3] + w / 2, [domain["audio"][k]["test"] for k, _ in audio_keys[:3]], width=w, label="audio_test")
    axes[0, 1].set_xticks(x[:3])
    axes[0, 1].set_xticklabels([label for _, label in audio_keys[:3]], rotation=18, ha="right")
    axes[0, 1].set_title("Âm thanh: mức năng lượng và nền nhiễu")
    axes[0, 1].legend()

    axes[1, 0].bar(x[:2] - w / 2, [domain["audio"][k]["train"] for k in ["duration_median_sec", "silence_median"]], width=w, label="audio_train")
    axes[1, 0].bar(x[:2] + w / 2, [domain["audio"][k]["test"] for k in ["duration_median_sec", "silence_median"]], width=w, label="audio_test")
    axes[1, 0].set_xticks(x[:2])
    axes[1, 0].set_xticklabels(["Thời lượng median (s)", " im lặng median"], rotation=12, ha="right")
    axes[1, 0].set_title("Âm thanh: thời lượng và độ im lặng")
    axes[1, 0].legend()

    labels = EMOTIONS
    diff_face = [domain["face_label_percentage_point_difference_test_minus_train"][e] for e in labels]
    diff_audio = [domain["audio_label_percentage_point_difference_test_minus_train"][e] for e in labels]
    xx = np.arange(len(labels))
    axes[1, 1].bar(xx - w / 2, diff_face, width=w, label="Ảnh: test − train")
    axes[1, 1].bar(xx + w / 2, diff_audio, width=w, label="Âm thanh: test − train")
    axes[1, 1].axhline(0, color="#111827", linewidth=0.8)
    axes[1, 1].set_xticks(xx)
    axes[1, 1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1, 1].set_ylabel("Điểm phần trăm (pp)")
    axes[1, 1].set_title("Chênh lệch phân phối nhãn Test − Train")
    axes[1, 1].legend()
    fig.suptitle("3.1 — Domain shift có hệ thống giữa bộ Train và bộ Test", fontsize=13, fontweight="bold")
    return save_plot(fig, "13_domain_shift.png")


def plot_audio_visualization(audio_results: dict[str, Any], records_map: dict[str, list[dict[str, Any]]]) -> str:
    """Waveform, Spectrogram, Mel-Spectrogram cho 1 mẫu đại diện mỗi bộ âm thanh."""
    import librosa

    names = list(audio_results.keys())
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 2.8 * len(names)))
    if len(names) == 1:
        axes = axes[None, :]
    for row, name in enumerate(names):
        picks = [r for r in records_map[name] if r["readable"] and r["label"] == "happy"]
        rec = picks[len(picks) // 2] if picks else next((r for r in records_map[name] if r["readable"]), None)
        if rec is None:
            continue
        y, sr = sf.read(str(RAW / name / rec["path"]), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        t = np.arange(len(y)) / sr
        axes[row, 0].plot(t, y, linewidth=0.4)
        axes[row, 0].set_title(f"{name}: Waveform ({rec['label']})")
        axes[row, 0].set_xlabel("Giây")

        n_fft = 1024
        _, _, Z = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - 256)
        S_db = 20 * np.log10(np.maximum(np.abs(Z), 1e-6))
        axes[row, 1].pcolormesh(t[: S_db.shape[1]], np.fft.rfftfreq(n_fft, 1 / sr), S_db, shading="auto", cmap="viridis")
        axes[row, 1].set_ylim(0, min(8000, sr / 2))
        axes[row, 1].set_title("Spectrogram")
        axes[row, 1].set_xlabel("Giây")
        axes[row, 1].set_ylabel("Hz")

        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        axes[row, 2].pcolormesh(t[: mel_db.shape[1]], np.arange(64), mel_db, shading="auto", cmap="magma")
        axes[row, 2].set_title("Mel-Spectrogram")
        axes[row, 2].set_xlabel("Giây")
        axes[row, 2].set_ylabel("Mel bin")
    fig.suptitle("Trực quan hóa tín hiệu âm thanh (mẫu lớp happy)", fontsize=12)
    return save_plot(fig, "11_audio_visualization.png")
