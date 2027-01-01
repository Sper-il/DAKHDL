"""Tiền xử lý ảnh: RGB đồng nhất, khung vuông thống nhất, resize 224x224.

Quy tắc hiện hành (khung vuông thống nhất, thay cho crop Haar mở rộng 20%
kèm fallback toàn ảnh):
- Đọc bằng header thật (cv2.imdecode), bỏ alpha trên nền trắng, chuyển về RGB 3 kênh.
- Mọi ảnh đều cho ra một khung VUÔNG duy nhất rồi mới resize, nên không còn
  hai phân phối đầu vào (mặt crop chặt và toàn ảnh) trộn lẫn theo lớp:
  - Phát hiện được mặt: khung vuông căn giữa mặt, cạnh bằng
    ``FACE_SQUARE_FACTOR`` (1,4) lần cạnh lớn nhất của hộp mặt, kẹp trong ảnh.
  - Không phát hiện: center-crop vuông cạnh bằng ``FALLBACK_CENTER_RATIO``
    (90%) cạnh ngắn nhất của ảnh — không dùng toàn ảnh gốc.
- Bộ phát hiện dùng Haar có sẵn trong repo, thử lần lượt ảnh gốc, ảnh cân
  bằng sáng CLAHE và bản lật ngang trước khi chịu thua và rơi xuống fallback.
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
    FACE_SQUARE_FACTOR,
    FALLBACK_CENTER_RATIO,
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


def _detect_on_variant(gray: np.ndarray, scale: float) -> tuple[int, int, int, int] | None:
    """Chạy Haar một lần trên một biến thể ảnh đã phóng theo ``scale``."""
    scaled = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    faces = _get_cascade().detectMultiScale(
        scaled, scaleFactor=1.1, minNeighbors=3, minSize=HAAR_MIN_FACE
    )
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    return int(x / scale), int(y / scale), int(fw / scale), int(fh / scale)


def detect_face_box(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """Phát hiện hộp mặt lớn nhất bằng Haar, thử nhiều biến thể ảnh.

    Thứ tự thử (dừng ngay khi trúng): ảnh gốc, ảnh cân bằng sáng CLAHE,
    bản lật ngang (quy đổi hộp về hệ tọa độ gốc). Ảnh nhỏ (<100 px, ví dụ
    FER+ 48x48) được phóng 3x bằng INTER_CUBIC trước khi detect để Haar
    bắt được mặt mờ/góc lệch tốt hơn bản phóng 2x trước đây. Cách thử
    nhiều biến thể này làm giảm tỉ lệ trượt và giảm độ lệch tỉ lệ phát
    hiện theo lớp mà không cần thêm thư viện mới.
    """
    h, w = gray.shape[:2]
    scale = 3.0 if min(h, w) < 100 else 2.0 if min(h, w) < 200 else 1.0

    box = _detect_on_variant(gray, scale)
    if box is not None:
        return box

    # Biến thể 2: cân bằng sáng CLAHE, cứu các ảnh mờ/tối khiến Haar trượt.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    box = _detect_on_variant(clahe, scale)
    if box is not None:
        return box

    # Biến thể 3: lật ngang, cứu các mặt hơi nghiêng; hộp được lật ngược lại.
    flipped = cv2.flip(gray, 1)
    box = _detect_on_variant(flipped, scale)
    if box is not None:
        x, y, fw, fh = box
        return int(w - x - fw), y, fw, fh
    return None


def expand_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Mở rộng hộp mặt thêm ``FACE_EXPAND_RATIO`` mỗi phía, kẹp trong ảnh.

    Hàm cũ giữ lại để tương thích ngược với các script kiểm tra; pipeline
    tiền xử lý hiện tại dùng ``_square_box`` thay thế.
    """
    x, y, fw, fh = box
    pad_x = int(round(fw * FACE_EXPAND_RATIO))
    pad_y = int(round(fh * FACE_EXPAND_RATIO))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + fw + pad_x)
    y1 = min(height, y + fh + pad_y)
    return x0, y0, x1, y1


def _square_box(cx: float, cy: float, side: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Khung vuông cạnh ``side`` căn giữa (cx, cy), kẹp hoàn toàn trong ảnh."""
    side = int(min(round(side), width, height))
    side = max(side, 1)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), width - side)
    y0 = min(max(y0, 0), height - side)
    return x0, y0, x0 + side, y0 + side


def _face_square_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    """Khung vuông căn giữa mặt, cạnh = FACE_SQUARE_FACTOR x cạnh lớn nhất hộp mặt."""
    x, y, fw, fh = box
    side = FACE_SQUARE_FACTOR * max(fw, fh)
    return _square_box(x + fw / 2, y + fh / 2, side, width, height)


def _fallback_square_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Center-crop vuông khi không phát hiện mặt: cạnh = FALLBACK_CENTER_RATIO x cạnh ngắn nhất."""
    side = FALLBACK_CENTER_RATIO * min(width, height)
    return _square_box(width / 2, height / 2, side, width, height)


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
        # Khung vuông căn giữa mặt: mặt luôn là đối tượng chính giữa khung.
        x0, y0, x1, y1 = _face_square_box(box, w, h)
        face_detected, crop_mode = True, "square-face-1.4x"
    else:
        # Fallback vẫn là khung vuông căn giữa ảnh, không dùng toàn ảnh gốc
        # để bố cục đầu vào đồng nhất với nhánh phát hiện được mặt.
        x0, y0, x1, y1 = _fallback_square_box(w, h)
        face_detected, crop_mode = False, "square-center-fallback-0.90"
    cropped = img[y0:y1, x0:x1]
    used_box = [x0, y0, x1 - x0, y1 - y0]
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
