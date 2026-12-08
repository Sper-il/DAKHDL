"""Thư viện tính metric cho bước EVAL (mặt / tiếng / fusion).

Hàm chính theo đặc tả `plan_remaining.md` bước 2.1 & 2.3:
  - `evaluate_branch(model, loader, device)` -> accuracy, f1_macro, confusion_matrix, inference_time_ms
  - `evaluate_fusion(face_model, audio_model, loader_pairs, w_face, w_audio)` -> như trên
    + w_face, w_audio, e2e_latency_ms

Nguyên tắc:
  - Dùng `sklearn.metrics` cho accuracy / f1_macro / confusion_matrix.
  - Đo latency **phải** có `torch.cuda.synchronize()` (nếu chạy CUDA).
  - Logic fusion **không** viết lại ở đây — dùng `fuse_probs` từ `src/fusion.py`.
  - `evaluate_fusion` assert `yf == ya` (nhãn 2 nhánh phải khớp từng cặp).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ..models.fusion import fuse_probs
from ..data.labels import class_names, class_names_vi

__all__ = [
    "evaluate_branch", "evaluate_fusion", "per_class_f1", "top_k_accuracy",
    "evaluate_by_source", "measure_latency",
    "summarize_probs", "evaluate_fusion_weights", "collect_pair_probs",
    "compute_metrics", "format_report", "confusion_to_text",
]


# ----------------------------------------------------------------- metrics cơ bản
def compute_metrics(y_true, y_pred, n_classes: int = 7) -> dict:
    """Metrics đầy đủ cho 1 nhánh (hoặc cho fusion).

    F1-macro là chỉ số chính: val/test lệch mạnh theo lớp (mặt disgust ít mẫu,
    happy rất nhiều) nên accuracy tổng không đáng tin.

    Args:
        y_true: nhãn thật (mảng 1D).
        y_pred: nhãn dự đoán (mảng 1D).
        n_classes: số lớp cảm xúc.

    Returns:
        dict với `accuracy`, `f1_macro`, `f1_weighted`, `precision_macro`,
        `recall_macro`, `confusion_matrix`, `per_class`, `n_samples`.
    """
    from sklearn.metrics import (f1_score, precision_score, recall_score)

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
        ten = class_names(n_classes)[i] if i < n_classes else str(i)
        ten_vi = class_names_vi(n_classes)[i] if i < n_classes else ""
        per_class.append({
            "id": i,
            "class": ten,
            "emotion": ten,
            "emotion_vi": ten_vi,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": int((y_true == i).sum()),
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
        "n": int(len(y_true)),
    }


def format_report(name: str, m: dict) -> str:
    """Bảng metrics dạng text (tiếng Việt, có dấu)."""
    lines = [f"\n===== {name} =====",
             f"  n={m['n_samples']}  accuracy={m['accuracy']:.4f}  "
             f"F1-macro={m['f1_macro']:.4f}  F1-weighted={m['f1_weighted']:.4f}",
             f"  {'lớp':<12}{'prec':>8}{'recall':>8}{'F1':>8}{'support':>9}"]
    for c in m["per_class"]:
        ten = c.get("class") or c.get("emotion") or str(c.get("id", ""))
        lines.append(f"  {ten:<12}{c['precision']:>8.4f}"
                     f"{c['recall']:>8.4f}{c['f1']:>8.4f}{c['support']:>9d}")
    return "\n".join(lines)


def confusion_to_text(cm: list[list[int]], n_classes: int = 7) -> str:
    """Ma trận nhầm lẫn dạng bảng text (hàng = thật, cột = dự đoán)."""
    head = "  " + " " * 12 + "".join(f"{i:>7d}" for i in range(n_classes))
    lines = [head]
    danh_sach = class_names(n_classes) if n_classes <= 7 else []
    for i, row in enumerate(cm):
        ten = danh_sach[i] if i < len(danh_sach) else str(i)
        lines.append(f"  {ten:<12}" + "".join(f"{v:>7d}" for v in row))
    return "\n".join(lines)


# ----------------------------------------------------------------- tiện ích
def _sync(device):
    """Đồng bộ GPU để đo latency chính xác (bắt buộc theo đặc tả)."""
    if getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_latency(fn, device, warmup: int = 5, repeats: int = 20):
    """Đo thời gian chạy `fn()` (ms), đã loại trừ warmup.

    Trả về (mean_ms, p50_ms, p95_ms).
    """
    for _ in range(warmup):
        fn()
    _sync(device)

    times = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return float(arr.mean()), float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def per_class_f1(y_true, y_pred, num_classes: int):
    """F1 từng lớp (macro) — cần cho báo cáo vì 3 lớp mới rất ít mẫu."""
    return f1_score(y_true, y_pred, labels=list(range(num_classes)),
                    average=None, zero_division=0)


def top_k_accuracy(probs, y_true, k: int = 2) -> float:
    """Tỉ lệ mẫu mà nhãn đúng nằm trong top-k xác suất cao nhất."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if probs.ndim == 1:
        probs = probs[None, :]
    k = min(k, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float((topk == y_true[:, None]).any(axis=1).mean())


def evaluate_by_source(y_true, y_pred, sources, num_classes: int) -> dict:
    """Chia nhỏ kết quả theo nguồn dữ liệu (RAVDESS / CREMA-D / ASVP) để kiểm tra domain shift."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sources = np.asarray(sources)
    out = {}
    for g in sorted(set(sources.tolist())):
        m = sources == g
        if not m.any():
            continue
        out[str(g)] = {
            "n": int(m.sum()),
            "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
            "f1_macro": float(f1_score(y_true[m], y_pred[m], labels=list(range(num_classes)),
                                       average="macro", zero_division=0)),
        }
    return out


def _precision_recall_f1(cm):
    """Tính P/R/F1 từ confusion matrix (hàng = thật, cột = dự đoán)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(tp), where=denom > 0)
    return prec, rec, f1, support.astype(int)


def summarize_probs(probs, y_true, num_classes: int, class_names=None) -> dict:
    """Tóm tắt metric từ (xác suất, nhãn) — dùng cho tập con ghép cặp.

    Cùng bộ metric với `evaluate_branch` nhưng không cần model/loader.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if probs.ndim == 1:
        probs = probs[None, :]
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                          average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    p_c, r_c, f_c, s_c = _precision_recall_f1(cm)
    res = {
        "accuracy": acc,
        "f1_macro": f1m,
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
        "loss": float(-np.log(p_true).mean()),
        "top2_accuracy": top_k_accuracy(probs, y_true, 2),
        "per_class": [],
    }
    for i in range(num_classes):
        res["per_class"].append({
            "class": (class_names[i] if class_names else str(i)),
            "precision": float(p_c[i]), "recall": float(r_c[i]),
            "f1": float(f_c[i]), "support": int(s_c[i]),
        })
    return res


# ----------------------------------------------------------------- đánh giá nhánh đơn
def evaluate_branch(model, loader, device, num_classes: int = None, use_amp: bool = False,
                    class_names=None):
    """Đánh giá 1 nhánh (mặt hoặc tiếng) trên loader test.

    Trả về dict:
      accuracy, f1_macro, confusion_matrix (list NxN), inference_time_ms,
      + per_class, top2_accuracy, loss (NLL), n, latency_p50_ms, latency_p95_ms
    """
    device = torch.device(device)
    model.eval()
    use_amp = bool(use_amp) and device.type == "cuda"

    # ---- suy luận thu thập xác suất
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            # Hỗ trợ cả 2 kiểu batch: dict {"image"/"mel", "label"} hoặc tuple (x, y, ...)
            if isinstance(batch, dict):
                x = batch.get("image")
                if x is None:
                    x = batch.get("mel")
                y = batch.get("label")
            else:
                x, y = batch[0], batch[1]
            x = x.to(device, non_blocking=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(x)
            else:
                logits = model(x)
            all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            all_labels.append(y.cpu().numpy())
    probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)

    if num_classes is None:
        num_classes = int(probs.shape[1])
    y_pred = probs.argmax(axis=1)

    # ---- metric
    acc = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                          average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # ---- latency suy luận (1 mẫu / lượt, batch đầu tiên của loader)
    _first = next(iter(loader))
    _x0 = _first.get("image") if isinstance(_first, dict) and _first.get("image") is not None \
        else (_first.get("mel") if isinstance(_first, dict) else _first[0])
    x0 = _x0.to(device)
    if x0.shape[0] > 1:
        x0 = x0[:1]

    def _one():
        with torch.no_grad():
            model(x0)

    mean_ms, p50, p95 = measure_latency(_one, device)

    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    res = {
        "accuracy": acc,
        "f1_macro": f1m,
        "confusion_matrix": cm.tolist(),
        "inference_time_ms": mean_ms,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "n": int(len(y_true)),
        "loss": float(-np.log(p_true).mean()),
        "top2_accuracy": top_k_accuracy(probs, y_true, 2),
        "per_class": [],
    }

    p_c, r_c, f_c, s_c = _precision_recall_f1(cm)
    for i in range(num_classes):
        res["per_class"].append({
            "class": (class_names[i] if class_names else str(i)),
            "precision": float(p_c[i]), "recall": float(r_c[i]),
            "f1": float(f_c[i]), "support": int(s_c[i]),
        })
    return res


# ----------------------------------------------------------------- đánh giá fusion
@torch.no_grad()
def collect_pair_probs(face_model, audio_model, loader_pairs, device, use_amp: bool = False):
    """Chạy 2 model trên loader cặp, trả (probs_face, probs_audio, labels).

    Chỉ chạy forward **một lần** — dùng để quét nhiều trọng số `w_face`
    mà không phải suy luận lại từ đầu cho mỗi giá trị.
    """
    device = torch.device(device)
    face_model.eval()
    audio_model.eval()
    use_amp = bool(use_amp) and device.type == "cuda"

    pf_all, pa_all, y_all = [], [], []
    for xf, xa, yf, ya in loader_pairs:
        xf = xf.to(device, non_blocking=True)
        xa = xa.to(device, non_blocking=True)
        yf_np = np.asarray(yf)
        ya_np = np.asarray(ya)
        # Bắt buộc: nhãn của 2 nhánh phải khớp từng cặp
        assert np.array_equal(yf_np, ya_np), (
            "Nhãn mặt và tiếng trong cặp phải khớp (yf == ya). "
            f"Không khớp ở {int((yf_np != ya_np).sum())} mẫu.")

        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lf = face_model(xf)
                la = audio_model(xa)
        else:
            lf = face_model(xf)
            la = audio_model(xa)

        pf_all.append(torch.softmax(lf.float(), dim=1).cpu().numpy())
        pa_all.append(torch.softmax(la.float(), dim=1).cpu().numpy())
        y_all.append(yf_np)

    return (np.concatenate(pf_all), np.concatenate(pa_all), np.concatenate(y_all))


def evaluate_fusion_weights(pf, pa, y_true, weights, num_classes: int, method: str = "geometric",
                             class_names=None):
    """Quét nhiều trọng số `w_face` trên cặp đã tính xác suất.

    `w_face` là trọng số của nhánh MẶT; nhánh tiếng nhận `1 - w_face`.
    Trả về list dict, mỗi phần tử là metrics của 1 giá trị w (không có latency).
    """
    out = []
    for w in weights:
        w = float(w)
        p = fuse_probs(pf, pa, w, 1.0 - w, method)
        res = summarize_probs(p, y_true, num_classes, class_names)
        res["w_face"] = w
        res["w_audio"] = 1.0 - w
        res["method"] = method
        out.append(res)
    return out


def evaluate_fusion(face_model, audio_model, loader_pairs, w_face: float = 0.5,
                    w_audio: float = 0.5, device="cpu", num_classes: int = None,
                    use_amp: bool = False, method: str = "geometric", class_names=None):
    """Đánh giá late fusion trên các cặp (mặt, tiếng) đã ghép.

    `loader_pairs` là iterable yield (x_face, x_audio, y_f, y_a) — nhãn 2 nhánh
    PHẢI khớp từng cặp (assert `yf == ya`), vì đây là cặp thật đã ghép sẵn.

    Trả về dict: accuracy, f1_macro, confusion_matrix, inference_time_ms,
    + w_face, w_audio, e2e_latency_ms, method.
    """
    device = torch.device(device)
    face_model.eval()
    audio_model.eval()
    use_amp = bool(use_amp) and device.type == "cuda"

    pf_all, pa_all, y_all = collect_pair_probs(face_model, audio_model, loader_pairs,
                                                device, use_amp)
    probs = fuse_probs(pf_all, pa_all, w_face, w_audio, method)
    y_true = y_all

    if num_classes is None:
        num_classes = int(probs.shape[1])
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                          average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # ---- latency end-to-end: mặt + tiếng + fusion trên 1 cặp
    it = iter(loader_pairs)
    try:
        xf0, xa0, _, _ = next(it)
    except StopIteration:
        raise ValueError("loader_pairs rỗng, không đo được latency.")
    xf0 = xf0[:1].to(device)
    xa0 = xa0[:1].to(device)

    def _one():
        with torch.no_grad():
            lf = face_model(xf0)
            la = audio_model(xa0)
            pf = torch.softmax(lf.float(), dim=1).cpu().numpy()
            pa = torch.softmax(la.float(), dim=1).cpu().numpy()
            fuse_probs(pf, pa, w_face, w_audio, method)

    mean_ms, p50, p95 = measure_latency(_one, device)

    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    p_c, r_c, f_c, s_c = _precision_recall_f1(cm)
    res = {
        "accuracy": acc,
        "f1_macro": f1m,
        "confusion_matrix": cm.tolist(),
        "inference_time_ms": mean_ms,
        "w_face": float(w_face),
        "w_audio": float(w_audio),
        "method": method,
        "e2e_latency_ms": mean_ms,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "n": int(len(y_true)),
        "loss": float(-np.log(p_true).mean()),
        "top2_accuracy": top_k_accuracy(probs, y_true, 2),
        "per_class": [],
    }
    for i in range(num_classes):
        res["per_class"].append({
            "class": (class_names[i] if class_names else str(i)),
            "precision": float(p_c[i]), "recall": float(r_c[i]),
            "f1": float(f_c[i]), "support": int(s_c[i]),
        })
    return res
