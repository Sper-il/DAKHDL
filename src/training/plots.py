"""Vẽ biểu đồ theo dõi huấn luyện từ history.csv (loss, macro-F1, learning rate)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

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


def best_epoch_info(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Epoch có validation macro-F1 cao nhất (đây là epoch của checkpoint best.pt)."""
    best: dict[str, Any] = {"epoch": None, "val_macro_f1": None}
    for i, row in enumerate(rows):
        value = row.get("val_macro_f1")
        if value is None or value != value:  # NaN
            continue
        if best["val_macro_f1"] is None or value > float(best["val_macro_f1"]):
            best = {"epoch": int(row.get("epoch", i + 1)), "val_macro_f1": float(value)}
    return best


def plot_training_history(history_csv: Path, output_png: Path) -> Path | None:
    """Vẽ 4 panel: loss, macro-F1, accuracy và learning rate theo epoch.

    Panel macro-F1 đánh dấu epoch tốt nhất trên Validation bằng dấu sao;
    đây chính là epoch mà ``best.pt`` được lưu. Trả None nếu chưa có dữ liệu.
    Hàm được gọi lại sau mỗi epoch nên file PNG luôn phản ánh tiến độ mới nhất.
    """
    rows = load_history(history_csv)
    epochs = [r.get("epoch", i + 1) for i, r in enumerate(rows)]
    if len(rows) < 1:
        return None

    def series(key: str) -> list[float]:
        return [r.get(key, float("nan")) for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax_loss, ax_f1, ax_acc, ax_lr = axes.ravel()

    ax_loss.plot(epochs, series("train_loss"), marker="o", markersize=3, label="Train loss")
    ax_loss.plot(epochs, series("val_loss"), marker="o", markersize=3, label="Validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss theo epoch")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    ax_f1.plot(epochs, series("train_macro_f1"), marker="o", markersize=3, label="Train macro-F1")
    ax_f1.plot(epochs, series("val_macro_f1"), marker="o", markersize=3, label="Validation macro-F1")
    best = best_epoch_info(rows)
    if best["epoch"] is not None:
        ax_f1.scatter(
            [best["epoch"]], [best["val_macro_f1"]], s=180, marker="*",
            color="red", edgecolors="black", zorder=5,
            label=f"Best epoch {best['epoch']} (val F1={best['val_macro_f1']:.4f})",
        )
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Macro-F1")
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.set_title("Macro-F1 theo epoch (sao = checkpoint tốt nhất)")
    ax_f1.grid(alpha=0.3)
    ax_f1.legend()

    ax_acc.plot(epochs, series("train_accuracy"), marker="o", markersize=3, label="Train accuracy")
    ax_acc.plot(epochs, series("val_accuracy"), marker="o", markersize=3, label="Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Accuracy theo epoch")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(alpha=0.3)
    ax_acc.legend()

    ax_lr.plot(epochs, series("lr"), marker="o", markersize=3, color="tab:purple", label="Learning rate")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning rate")
    ax_lr.set_title("Learning rate theo epoch")
    ax_lr.ticklabel_format(useOffset=False, style="plain")
    ax_lr.grid(alpha=0.3)
    ax_lr.legend()

    fig.suptitle(
        f"Theo dõi huấn luyện ({history_csv.parent.name}) — {len(rows)} epoch, "
        f"best val macro-F1 epoch {best['epoch']}",
        fontsize=13,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return output_png
