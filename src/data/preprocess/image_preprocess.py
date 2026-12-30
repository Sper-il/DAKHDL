"""Tiền xử lý ảnh (đặc tả 3.5): RGB đồng nhất, crop khuôn mặt nhất quán, resize 224x224.

Quy tắc đúng như báo cáo EDA mục 3.5:
- Đọc bằng header thật (cv2.imdecode), bỏ alpha trên nền trắng, chuyển về RGB 3 kênh.
- Nếu Haar Cascade phát hiện khuôn mặt lớn nhất, crop hộp mặt mở rộng 20% mỗi phía;
  nếu không phát hiện, giữ nguyên ảnh (center crop toàn ảnh) — không loại mẫu.
- Resize về 224x224 (INTER_AREA khi thu nhỏ, INTER_LINEAR khi phóng to).
- Đầu ra lưu PNG RGB uint8; thống kê chuẩn hóa (mean/std) tính trên train split
  và ghi vào stats.json, loader khi huấn luyện mới chuẩn hóa về [0,1]/ImageNet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .common import label_index, raw_path
from .config import (
    CASCADE_PATH,
    FACE_EXPAND_RATIO,
    HAAR_MIN_FACE,
    IMAGE_SIZE,
)

_CASCADE: cv2.CascadeClassifier | None = None


def _get_cascade() -> cv2.CascadeClassifier:
    global _CASCADE
    if _CASCADE is None:
        _CASCADE = cv2.CascadeClassifier(str(CASCADE_PATH))
        if _CASCADE.empty():
            raise RuntimeError(f"Không tải được Haar cascade: {CASCADE_PATH}")
    return _CASCADE


def detect_face_box(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """Phát hiện hộp mặt lớn nhất, đúng tham số đã dùng ở Image EDA.

    Ảnh nhỏ (<100 px, ví dụ FER+ 48x48) được phóng 2x bằng INTER_CUBIC trước
    khi detect rồi quy đổi hộp về hệ tọa độ gốc.
    """
    h, w = gray.shape[:2]
    scale = 2.0 if min(h, w) < 100 else 1.0
    scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else gray
    faces = _get_cascade().detectMultiScale(scaled, scaleFactor=1.1, minNeighbors=3, minSize=HAAR_MIN_FACE)
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    return int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)


def expand_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, fw, fh = box
    pad_x = int(round(fw * FACE_EXPAND_RATIO))
    pad_y = int(round(fh * FACE_EXPAND_RATIO))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + fw + pad_x)
    y1 = min(height, y + fh + pad_y)
    return x0, y0, x1, y1


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Chuyển ảnh cv2 (BGR/BGRA/gray/RGB đã đọc) về RGB uint8 3 kênh."""
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        # Bỏ alpha trên nền trắng: out = fg*alpha + 255*(1-alpha), alpha theo kênh 4.
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        comp = bgr * alpha + 255.0 * (1.0 - alpha)
        rgb = cv2.cvtColor(comp.astype(np.uint8), cv2.COLOR_BGR2RGB)
    elif img.shape[2] == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Số kênh không hỗ trợ: {img.shape}")
    return np.ascontiguousarray(rgb)


def preprocess_image_array(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = img.shape[:2]
    gray = img if img.ndim == 2 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    box = detect_face_box(gray)
    if box is not None:
        x0, y0, x1, y1 = expand_box(box, w, h)
        cropped = img[y0:y1, x0:x1]
        face_detected, crop_mode = True, "haar-expanded-20pct"
        used_box = [x0, y0, x1 - x0, y1 - y0]
    else:
        cropped = img
        face_detected, crop_mode = False, "full-image"
        used_box = [0, 0, w, h]
    rgb = to_rgb(cropped)
    interp = cv2.INTER_AREA if (rgb.shape[0] > IMAGE_SIZE or rgb.shape[1] > IMAGE_SIZE) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interp)
    info = {
        "face_detected": face_detected,
        "crop_mode": crop_mode,
        "crop_box": used_box,
        "orig_width": int(w),
        "orig_height": int(h),
    }
    return np.ascontiguousarray(resized), info


def channel_sums(img_rgb: np.ndarray) -> tuple[list[float], list[float], int]:
    px = img_rgb.reshape(-1, 3).astype(np.float64)
    return px.sum(axis=0).tolist(), (px * px).sum(axis=0).tolist(), int(px.shape[0])


def process_one_image(args: tuple[str, str, str, str, str]) -> dict[str, Any]:
    """Xử lý 1 ảnh theo manifest. args = (dataset, split, label, rel, out_rel)."""
    dataset, split, label, rel, out_rel = args
    src = raw_path(dataset, rel)
    dst = Path(out_rel)
    row: dict[str, Any] = {
        "dataset": dataset, "split": split, "label": label, "label_index": label_index(label),
        "source_path": rel, "output_path": dst.as_posix(), "status": "ok", "error": "",
        "face_detected": "", "crop_mode": "", "orig_width": "", "orig_height": "",
        "sum_r": 0.0, "sum_g": 0.0, "sum_b": 0.0, "sumsq_r": 0.0, "sumsq_g": 0.0, "sumsq_b": 0.0, "n_pixels": 0,
    }
    try:
        img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            raise ValueError("cv2.imdecode trả về None")
        out_img, info = preprocess_image_array(img)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(dst), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("cv2.imwrite thất bại")
        sums, sumsqs, n = channel_sums(out_img)
        row.update({
            "face_detected": int(info["face_detected"]),
            "crop_mode": info["crop_mode"],
            "orig_width": info["orig_width"], "orig_height": info["orig_height"],
            "sum_r": sums[0], "sum_g": sums[1], "sum_b": sums[2],
            "sumsq_r": sumsqs[0], "sumsq_g": sumsqs[1], "sumsq_b": sumsqs[2], "n_pixels": n,
        })
    except Exception as exc:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row
