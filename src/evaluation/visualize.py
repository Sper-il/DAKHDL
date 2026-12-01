"""Ve bieu do danh gia: loss curve, confusion matrix, F1 theo lop.

Dung trong notebook Colab va CLI eval. Khong can seaborn — chi matplotlib.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import EMOTIONS, EMOTIONS_VI


def _plt():
    """Import matplotlib o che do Agg (server/Colab khong co man hinh)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrix(cm, path: str | Path, title: str = "Confusion matrix",
                          normalize: bool = False) -> str | None:
    """Ve confusion matrix. `cm` la list 2D hoac ndarray. Tra ve duong dan."""
    plt = _plt()
    cm = np.asarray(cm, dtype=float)
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
        fmt = "{:.2f}"
    else:
        fmt = "{:.0f}"

    n = len(cm)
    labels = EMOTIONS[:n] if n <= len(EMOTIONS) else \
        [f"c{i}" for i in range(n)]
    fig, ax = plt.subplots(figsize=(1.05 * n + 2, 0.95 * n + 1.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    th = cm.max() / 2 if cm.max() else 1
    for i in range(n):
        for j in range(n):
            ax.text(j, i, fmt.format(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > th else "black", fontsize=8)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_per_class_f1(per_class: list[dict], path: str | Path,
                      title: str = "F1 theo lớp") -> str | None:
    """Bar chart F1 tung lop (ke ca recall/precision)."""
    plt = _plt()
    names = [c["emotion"] for c in per_class]
    f1 = [c["f1"] for c in per_class]
    prec = [c["precision"] for c in per_class]
    rec = [c["recall"] for c in per_class]
    sup = [c["support"] for c in per_class]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(9, 1.05 * len(names)), 4.6))
    ax.bar(x - w, prec, w, label="Precision", color="#4C78A8")
    ax.bar(x, rec, w, label="Recall", color="#F58518")
    ax.bar(x + w, f1, w, label="F1", color="#54A24B")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # ghi support duoi ten lop
    for i, s in enumerate(sup):
        ax.text(i, -0.16, f"n={s}", ha="center", va="top", fontsize=7,
                transform=ax.get_xaxis_transform(), clip_on=False)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_loss_curve(history: list[dict], path: str | Path,
                    title: str = "Training curve") -> str | None:
    """Ve loss train/val + F1 val tu history trong metrics.json."""
    plt = _plt()
    if not history:
        return None
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].plot(ep, [h.get("train_loss") for h in history], "o-", label="train")
    ax[0].plot(ep, [h.get("val_loss") for h in history], "s-", label="val")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(ep, [h.get("val_f1_macro") for h in history], "o-",
               color="#54A24B", label="val F1-macro")
    ax[1].plot(ep, [h.get("val_acc") for h in history], "s--",
               color="#4C78A8", label="val accuracy")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("score")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title("Validation metrics")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_f1_comparison(branches: dict[str, dict], path: str | Path,
                        title: str = "So sánh F1-macro giữa các nhánh") -> str | None:
    """Bar chart so sanh F1 giữa face/audio/fusion tren cung mot split."""
    plt = _plt()
    splits = sorted({sp for b in branches.values() for sp in b})
    if not splits:
        return None
    names = list(branches)
    x = np.arange(len(splits))
    w = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(1.6 * len(splits) + 3, 4.2))
    for i, name in enumerate(names):
        vals = [branches[name].get(sp, {}).get("f1_macro", 0.0)
                for sp in splits]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1-macro")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def load_metrics(run_dir: str | Path) -> dict:
    """Doc metrics.json tu run dir."""
    p = Path(run_dir) / "metrics.json"
    if not p.exists():
        raise FileNotFoundError(f"Khong tim thay {p}")
    return json.loads(p.read_text(encoding="utf-8"))


__all__ = [
    "EMOTIONS", "EMOTIONS_VI",
    "plot_confusion_matrix", "plot_per_class_f1", "plot_loss_curve",
    "plot_f1_comparison", "load_metrics",
]
