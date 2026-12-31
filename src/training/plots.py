"""Vẽ biểu đồ theo dõi huấn luyện từ history.csv (loss, macro-F1, accuracy, LR).

Điểm chọn checkpoint mới nằm ở cột ``selection_score`` (macro-F1 validation đã
làm mượt, xét cả trọng số thô và EMA) và cờ ``is_best_checkpoint``. Hàm
``best_epoch_info`` ưu tiên các cột này; với history cũ (chưa có các cột mới)
nó quay về đỉnh val_macro_f1 thô như bản trước.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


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
    """Thông tin checkpoint tốt nhất theo đúng tiêu chí trainer đã dùng lưu best.pt.

    - Nếu có cột ``is_best_checkpoint``: epoch cuối cùng được đánh dấu 1.
    - Nếu có cột ``selection_score``: epoch có điểm chọn cao nhất.
    - Ngược lại (history cũ): epoch có val_macro_f1 thô cao nhất.
    """
    best: dict[str, Any] = {"epoch": None, "val_macro_f1": None, "selection_score": None}

    marked = [r for r in rows if r.get("is_best_checkpoint") == 1]
    if marked:
        last = marked[-1]
        best["epoch"] = int(last.get("epoch", len(rows)))
        best["val_macro_f1"] = last.get("val_macro_f1")
        best["selection_score"] = last.get("selection_score")
        return best

    score_key = "selection_score" if any("selection_score" in r for r in rows) else "val_macro_f1"
    for i, row in enumerate(rows):
        value = row.get(score_key)
        if value is None or value != value:  # NaN
            continue
        if best["selection_score"] is None or value > float(best["selection_score"]):
            best = {
                "epoch": int(row.get("epoch", i + 1)),
                "val_macro_f1": row.get("val_macro_f1"),
                "selection_score": float(value),
            }
    return best


def _has(rows: list[dict[str, float]], key: str) -> bool:
    return any(key in r and r[key] == r[key] for r in rows)


def plot_training_history(history_csv: Path, output_png: Path) -> Path | None:
    """Vẽ 4 panel: loss, macro-F1, accuracy và learning rate theo epoch.

    Panel macro-F1 vẽ thêm đường đã làm mượt và đường EMA (khi có dữ liệu)
    cùng dấu sao tại epoch checkpoint tốt nhất thực sự được lưu.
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
    if _has(rows, "val_loss_ema"):
        ax_loss.plot(epochs, series("val_loss_ema"), linestyle="--", linewidth=1.2, label="Validation loss (EMA)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss theo epoch")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()

    ax_f1.plot(epochs, series("train_macro_f1"), marker="o", markersize=3, label="Train macro-F1")
    ax_f1.plot(epochs, series("val_macro_f1"), marker="o", markersize=3, label="Validation macro-F1 (thô)")
    if _has(rows, "val_macro_f1_smooth"):
        ax_f1.plot(epochs, series("val_macro_f1_smooth"), linewidth=2.0, label="Validation macro-F1 (đã làm mượt)")
    if _has(rows, "val_macro_f1_ema"):
        ax_f1.plot(epochs, series("val_macro_f1_ema"), linestyle="--", linewidth=1.2, label="Validation macro-F1 (EMA)")
    best = best_epoch_info(rows)
    if best["epoch"] is not None:
        star_y = best["selection_score"] if best["selection_score"] is not None else best["val_macro_f1"]
        if star_y is not None:
            ax_f1.scatter(
                [best["epoch"]], [star_y], s=180, marker="*",
                color="red", edgecolors="black", zorder=5,
                label=f"Best epoch {best['epoch']} (điểm chọn={float(star_y):.4f})",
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
        f"best epoch {best['epoch']}",
        fontsize=13,
    )
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return output_png
