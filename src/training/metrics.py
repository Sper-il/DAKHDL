"""Chỉ số đánh giá cho Bước 6: accuracy, macro-F1 và báo cáo theo lớp."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_metrics(y_true: list[int], y_pred: list[int], num_classes: int = 7) -> dict[str, Any]:
    """Tính accuracy và macro precision/recall/F1 (không phụ thuộc sklearn).

    Macro-F1 là chỉ số chính vì validation/test vẫn lệch lớp dù Train đã cân bằng.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if len(y_true_arr) == 0:
        return {"accuracy": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0, "per_class_f1": [0.0] * num_classes, "support": [0] * num_classes}
    accuracy = float(np.mean(y_true_arr == y_pred_arr))
    per_class_f1: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    support: list[int] = []
    for cls in range(num_classes):
        tp = int(np.sum((y_true_arr == cls) & (y_pred_arr == cls)))
        fp = int(np.sum((y_true_arr != cls) & (y_pred_arr == cls)))
        fn = int(np.sum((y_true_arr == cls) & (y_pred_arr != cls)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision)
        recalls.append(recall)
        per_class_f1.append(float(f1))
        support.append(int(np.sum(y_true_arr == cls)))
    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)) if precisions else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(per_class_f1)) if per_class_f1 else 0.0,
        "per_class_f1": per_class_f1,
        "per_class_precision": precisions,
        "per_class_recall": recalls,
        "min_class_recall": float(min(recalls)) if recalls else 0.0,
        "support": support,
    }


def majority_baseline_metrics(
    train_label_indices: list[int], val_label_indices: list[int], num_classes: int = 7
) -> dict[str, Any]:
    """Baseline đơn giản nhất: luôn dự đoán lớp phổ biến nhất của Train."""
    if not train_label_indices or not val_label_indices:
        return {"majority_class": None, "accuracy": 0.0, "macro_f1": 0.0}
    counts = np.bincount(np.asarray(train_label_indices), minlength=num_classes)
    majority = int(np.argmax(counts))
    preds = [majority] * len(val_label_indices)
    metrics = compute_metrics(val_label_indices, preds, num_classes=num_classes)
    return {"majority_class": majority, "majority_train_count": int(counts[majority]), **metrics}
