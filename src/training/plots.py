"""Vẽ biểu đồ theo dõi huấn luyện từ history.csv (loss, macro-F1, learning rate)."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(history_csv: Path) -> list[dict[str, float]]:
    if not history_csv.exists():
        return []
    rows: list[dict[str, float]] = []
    with history_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: dict[str, float] = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value) if value not in (None, "") else float("nan")
                except (TypeError, ValueError):
                    continue
            if parsed:
                rows.append(parsed)
    return rows


def plot_training_history(history_csv: Path, output_png: Path) -> Path | None:
    """Vẽ 2 panel: (loss train/val) và (macro-F1 train/val); trả None nếu chưa có dữ liệu."""
    rows = load_history(history_csv)
    epochs = [r.get("epoch", i) for i, r in enumerate(rows)]
    if len(rows) < 1:
        return None

    def series(key: str) -> list[float]:
        return [r.get(key, float("nan")) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, series("train_loss"), marker="o", markersize=3, label="Train loss")
    axes[0].plot(epochs, series("val_loss"), marker="o", markersize=3, label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss theo epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, series("train_macro_f1"), marker="o", markersize=3, label="Train macro-F1")
    axes[1].plot(epochs, series("val_macro_f1"), marker="o", markersize=3, label="Validation macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Macro-F1 theo epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"Theo dõi huấn luyện ({history_csv.parent.name})", fontsize=13)
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return output_png
