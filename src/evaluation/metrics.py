"""Tính metrics đánh giá: accuracy, F1-macro, F1 theo lớp, confusion matrix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral",
            "contempt", "boredom", "excited"]
EMOTIONS_VI = ["Giận dữ", "Ghê tởm", "Sợ hãi", "Vui vẻ", "Buồn", "Ngạc nhiên",
               "Trung tính", "Khinh bỉ", "Chán nản", "Hào hứng"]


def compute_metrics(y_true, y_pred, n_classes: int = 10) -> dict:
    """Metrics đầy đủ cho 1 nhánh.

    F1-macro là chỉ số chính: val/test lệch mạnh theo lớp (mặt disgust 82 vs
    happy 1500) nên accuracy tổng không đáng tin.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    per_class = []
    for i in range(n_classes):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        support = int((y_true == i).sum())
        per_class.append({
            "id": i,
            "emotion": EMOTIONS[i] if i < len(EMOTIONS) else f"class_{i}",
            "emotion_vi": EMOTIONS_VI[i] if i < len(EMOTIONS_VI) else "",
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
            "tp": tp, "fp": fp, "fn": fn,
        })

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted",
                                     zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro",
                                                 zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro",
                                           zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=list(range(n_classes))).tolist(),
        "per_class": per_class,
        "n_samples": int(len(y_true)),
    }


def format_report(name: str, m: dict) -> str:
    """In bảng metrics dạng text (tiếng Việt, có dấu)."""
    lines = [f"\n===== {name} =====",
             f"  n={m['n_samples']}  accuracy={m['accuracy']:.4f}  "
             f"F1-macro={m['f1_macro']:.4f}  F1-weighted={m['f1_weighted']:.4f}",
             f"  {'lớp':<12}{'prec':>8}{'recall':>8}{'F1':>8}{'support':>9}"]
    for c in m["per_class"]:
        lines.append(f"  {c['emotion']:<12}{c['precision']:>8.4f}"
                     f"{c['recall']:>8.4f}{c['f1']:>8.4f}{c['support']:>9d}")
    return "\n".join(lines)


def confusion_to_text(cm: list[list[int]], n_classes: int = 10) -> str:
    """Ma tran nham loi dang bang text (hang = true, cot = pred)."""
    head = "  " + " " * 11 + "".join(f"{i:>7d}" for i in range(n_classes))
    lines = [head]
    for i, row in enumerate(cm):
        name = EMOTIONS[i] if i < len(EMOTIONS) else str(i)
        lines.append(f"  {name:<11}" + "".join(f"{v:>7d}" for v in row))
    return "\n".join(lines)
