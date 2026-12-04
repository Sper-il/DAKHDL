"""Late fusion: gộp xác suất 2 nhánh mặt + tiếng.

Đây là **nguồn sự thật duy nhất** cho logic fusion — dùng chung cho:
  - `src/evaluation/metrics.py` (đo metric fusion trong bước EVAL)
  - `fuse_eval.py` (quét trọng số w_face)
  - `src/demo/emotion_predictor.py` (module suy luận cho giao diện)

Hai cơ chế hợp nhất:
  - `arithmetic`: p = w_face * p_face + w_audio * p_audio   (trung bình cộng)
  - `geometric` : p ∝ p_face^w_face * p_audio^w_audio       (trung bình nhân chuẩn hóa)

Hỗ trợ **cả NumPy lẫn PyTorch**: kiểu đầu vào được giữ nguyên, để dùng được trong
vòng eval (NumPy cho tốc độ) lẫn trong code PyTorch (không phải `.numpy()` khi
đang cần gradient hoặc đang ở trên GPU).
"""
from __future__ import annotations

import numpy as np

from ..data.labels import EMOTIONS, EMOTIONS_VI

__all__ = ["EMOTIONS", "EMOTIONS_VI", "FUSION_METHODS", "fuse_probs", "predict_fused"]

FUSION_METHODS = ("arithmetic", "geometric")

_EPS = 1e-9


def _is_torch(x) -> bool:
    """True nếu `x` là tensor PyTorch (kiểm tra theo module `torch` để tránh import thừa)."""
    return type(x).__module__.startswith("torch") and hasattr(x, "sum")


def _align_probs(p_face, p_audio):
    """Căn 2 phân bố về cùng số lớp (lấy `min`) rồi chuẩn hóa tổng = 1.

    Nhánh nào có ít lớp hơn (ví dụ checkpoint 7 lớp) sẽ bị cắt về phần lớp chung —
    7 lớp đầu của `EMOTIONS` luôn khớp nhau giữa mặt và tiếng.

    Trả về cùng kiểu với đầu vào (NumPy -> NumPy, Tensor -> Tensor).
    """
    if _is_torch(p_face) or _is_torch(p_audio):
        import torch

        pf = torch.as_tensor(p_face, dtype=torch.float32)
        pa = torch.as_tensor(p_audio, dtype=torch.float32)
        n = min(pf.shape[-1], pa.shape[-1])
        pf, pa = pf[..., :n], pa[..., :n]
        pf = pf / pf.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pa = pa / pa.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return pf, pa

    pf = np.asarray(p_face, dtype=np.float64)
    pa = np.asarray(p_audio, dtype=np.float64)
    n = min(pf.shape[-1], pa.shape[-1])
    pf, pa = pf[..., :n], pa[..., :n]
    pf = pf / np.clip(pf.sum(axis=-1, keepdims=True), 1e-12, None)
    pa = pa / np.clip(pa.sum(axis=-1, keepdims=True), 1e-12, None)
    return pf, pa


def fuse_probs(p_face, p_audio, w_face: float = 0.5, w_audio: float = 0.5,
               method: str = "geometric"):
    """Gộp 2 phân bố xác suất mặt + tiếng.

    Input : p_face, p_audio — shape [C] hoặc [N, C]; NumPy array hoặc torch.Tensor.
    Output: phân bố đã hợp nhất, cùng số lớp đã căn, tổng = 1; kiểu đầu ra khớp đầu vào.
    """
    if method not in FUSION_METHODS:
        raise ValueError(f"method phải là {FUSION_METHODS}, nhận được {method!r}")

    is_torch = _is_torch(p_face) or _is_torch(p_audio)
    if is_torch:
        import torch

        pf, pa = _align_probs(p_face, p_audio)
        w, wa = float(w_face), float(w_audio)
        total = w + wa
        if total <= 0:
            raise ValueError("w_face + w_audio phải > 0")
        w, wa = w / total, wa / total

        if method == "arithmetic":
            out = w * pf + wa * pa
        else:  # geometric — tương đương Product of Experts trên miền log
            logp = w * torch.log(pf.clamp_min(_EPS)) + wa * torch.log(pa.clamp_min(_EPS))
            logp = logp - logp.max(dim=-1, keepdim=True).values
            e = torch.exp(logp)
            out = e / e.sum(dim=-1, keepdim=True).clamp_min(_EPS)
        return out / out.sum(dim=-1, keepdim=True).clamp_min(_EPS)

    pf, pa = _align_probs(p_face, p_audio)
    w, wa = float(w_face), float(w_audio)
    total = w + wa
    if total <= 0:
        raise ValueError("w_face + w_audio phải > 0")
    w, wa = w / total, wa / total

    if method == "arithmetic":
        out = w * pf + wa * pa
    else:  # geometric — tương đương Product of Experts trên miền log
        logp = w * np.log(np.clip(pf, _EPS, 1.0)) + wa * np.log(np.clip(pa, _EPS, 1.0))
        logp -= logp.max(axis=-1, keepdims=True)
        e = np.exp(logp)
        out = e / np.clip(e.sum(axis=-1, keepdims=True), _EPS, None)
    return out / np.clip(out.sum(axis=-1, keepdims=True), _EPS, None)


def predict_fused(face_probs, audio_probs, w_face: float = 0.5, w_audio: float = 0.5,
                  method: str = "geometric"):
    """Từ xác suất 2 nhánh ra nhãn + confidence sau fusion."""
    p = fuse_probs(face_probs, audio_probs, w_face, w_audio, method)
    names = EMOTIONS[: p.shape[-1]]
    if _is_torch(p):
        conf, idx = p.max(dim=-1)
        if p.dim() == 1:
            return {"emotion": names[int(idx)], "confidence": float(conf),
                    "probs_fused": p.tolist()}
        return {"emotion": [names[int(i)] for i in idx.tolist()],
                "confidence": conf.tolist(), "probs_fused": p.tolist()}

    if p.ndim == 1:
        idx = int(np.argmax(p))
        return {"emotion": names[idx], "confidence": float(p[idx]), "probs_fused": p.tolist()}
    idx = p.argmax(axis=-1)
    return {"emotion": [names[int(i)] for i in idx],
            "confidence": p[np.arange(len(idx)), idx].tolist(),
            "probs_fused": p.tolist()}
