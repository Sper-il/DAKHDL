"""Augmentation dùng khi cân bằng vật lý Train lúc tiền xử lý.

Chỉ chứa hai hàm còn được pipeline hiện tại dùng:
- ``augment_waveform``: biến thể sóng âm cho audio_train Train.
- ``augment_image``: biến thể ảnh cho face_train Train.
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def augment_image(img: np.ndarray, rng: random.Random, profile: str = "strong") -> np.ndarray:
    """Biến đổi ảnh cho bản sao cân bằng vật lý và augmentation khi train.

    Các phép biến đổi: lật ngang, cắt ngẫu nhiên rồi phóng lại về kích thước
    gốc, xoay/dịch chuyển/phóng to thu nhỏ kèm shear nhẹ, thay đổi độ sáng và
    tương phản, làm mờ, thêm nhiễu và random erasing. Đầu ra giữ nguyên shape.
    profile="moderate" dùng cường độ vừa phải (crop 75-100%, scale 0,90-1,10,
    xác suất erasing thấp hơn) để lớp hiếm học được tín hiệu gốc.
    """
    h, w = img.shape[:2]
    out = img
    # Lật ngang.
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    # Cắt một cửa sổ ngẫu nhiên (60-100% chiều rộng/cao) rồi phóng về kích
    # thước gốc: mô phỏng khuôn mặt lệch vị trí và khác tỷ lệ trong khung,
    # kể cả trường hợp mặt nhỏ do rơi xuống fallback center-crop.
    crop_lo, scale_lo, scale_hi, erase_p = (0.60, 0.80, 1.20, 0.35) if profile != "moderate" else (0.75, 0.90, 1.10, 0.15)
    if rng.random() < 0.7 and h > 4 and w > 4:
        crop_w = max(4, int(w * rng.uniform(crop_lo, 1.0)))
        crop_h = max(4, int(h * rng.uniform(crop_lo, 1.0)))
        x0 = rng.randint(0, w - crop_w)
        y0 = rng.randint(0, h - crop_h)
        out = cv2.resize(out[y0:y0 + crop_h, x0:x0 + crop_w], (w, h), interpolation=cv2.INTER_LINEAR)
    # Affine mạnh hơn bản cũ (±12° -> ±18°, thêm shear nhẹ) để mô hình không
    # ghi nhớ vị trí/góc khuôn mặt cố định trong FER+.
    angle = rng.uniform(-18, 18)
    scale = rng.uniform(scale_lo, scale_hi)
    tx = rng.uniform(-0.08, 0.08) * w
    ty = rng.uniform(-0.08, 0.08) * h
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[0, 2] += tx
    m[1, 2] += ty
    m[0, 1] += rng.uniform(-0.08, 0.08)  # shear ngang nhẹ
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = rng.uniform(0.80, 1.20)   # tương phản
    beta = rng.uniform(-16, 16)       # độ sáng
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.30:
        noise_arr = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 5.0, out.shape)
        out = np.clip(out.astype(np.float32) + noise_arr, 0, 255).astype(np.uint8)
    # Random erasing mạnh và thường xuyên hơn: buộc model dùng toàn bộ khuôn mặt.
    if rng.random() < erase_p:
        ew, eh = rng.randint(w // 10, w // 4), rng.randint(h // 10, h // 4)
        ex, ey = rng.randint(0, max(0, w - ew - 1)), rng.randint(0, max(0, h - eh - 1))
        fill = out[ey:ey + eh, ex:ex + ew].mean(axis=(0, 1)) if out.ndim == 3 else out[ey:ey + eh, ex:ex + ew].mean()
        out[ey:ey + eh, ex:ex + ew] = fill
    return np.ascontiguousarray(out)


def spec_augment(
    mel: np.ndarray,
    rng: random.Random,
    max_freq_mask: int = 8,
    max_time_mask: int = 20,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    fill: float = 0.0,
) -> np.ndarray:
    """SpecAugment trên log-mel đã chuẩn hoá: che dải tần và đoạn thời gian.

    ``fill=0.0`` tương ứng giá trị trung bình sau khi chuẩn hoá theo từng bin,
    nên vùng bị che không tạo tín hiệu giả cực đoan. Chỉ áp dụng cho train.
    """
    out = np.array(mel, dtype=np.float32, copy=True)
    if out.ndim != 2:
        return out
    n_freq, n_time = out.shape
    for _ in range(num_freq_masks):
        width = rng.randint(1, max_freq_mask) if max_freq_mask > 0 else 0
        if width > 0 and n_freq > 0:
            start = rng.randint(0, max(0, n_freq - width))
            out[start:start + width, :] = fill
    for _ in range(num_time_masks):
        width = rng.randint(1, max_time_mask) if max_time_mask > 0 else 0
        if width > 0 and n_time > 0:
            start = rng.randint(0, max(0, n_time - width))
            out[:, start:start + width] = fill
    return out


def augment_waveform(y: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    out = y.astype(np.float32).copy()
    # Speed perturbation ±10%: mô phỏng người nói nhanh/chậm khác nhau.
    # Đây là khác biệt domain quan trọng giữa RAVDESS (train) và TESS (test).
    if rng.random() < 0.5 and len(out) > 1:
        factor = rng.uniform(0.9, 1.1)
        new_len = max(1, int(round(len(out) / factor)))
        positions = np.linspace(0, len(out) - 1, new_len)
        resampled = np.interp(positions, np.arange(len(out)), out).astype(np.float32)
        if new_len >= len(out):
            out = resampled[:len(out)]
        else:
            out = np.concatenate([resampled, np.zeros(len(out) - new_len, dtype=np.float32)])
    gain_db = rng.uniform(-4.0, 4.0)
    out *= 10 ** (gain_db / 20.0)
    shift = rng.randint(-1600, 1600)
    if shift > 0:
        out = np.concatenate([np.zeros(shift, dtype=np.float32), out])[: len(y)]
    elif shift < 0:
        out = np.concatenate([out[-shift:], np.zeros(-shift, dtype=np.float32)])
    if rng.random() < 0.5:
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) if len(out) else 0.0
        if rms > 0:
            snr_db = rng.uniform(25.0, 35.0)
            noise_std = rms / (10 ** (snr_db / 20.0))
            noise_rng = np.random.default_rng(rng.randrange(1 << 30))
            out += noise_rng.normal(0.0, noise_std, out.shape).astype(np.float32)
    if rng.random() < 0.4:
        seg = rng.randint(int(0.05 * sr), int(0.25 * sr))
        start = rng.randint(0, max(0, len(out) - seg))
        out[start:start + seg] = 0.0
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    cap = 10 ** (-1.0 / 20.0)
    if peak > cap:
        out *= cap / peak
    return out.astype(np.float32)


def augment_waveform_domain(y: np.ndarray, sr: int, rng: random.Random, level: str = "strong") -> np.ndarray:
    """Domain randomization mô phỏng miền ghi khác (RAVDESS -> TESS).

    Các phép biến đổi mạnh hơn ``augment_waveform`` thông thường, chỉ áp dụng
    cho split train lúc huấn luyện audio:
    - Nhiễu trắng hoặc nhiễu hồng ở SNR 8-30 dB (mô phỏng sàn nhiễu cao hơn).
    - Lọc band-pass bằng FFT với tần số cắt thấp/ngưỡng ngẫu nhiên (microphone khác).
    - Nghiêng phổ (spectral tilt) ngẫu nhiên qua FFT.
    - Speed perturbation 0,85-1,20 (giọng nói nhanh/chậm khác nhau).
    - Cộng tiếng vọng trễ (reverb đơn giản) mô phỏng phòng ghi khác.
    - Dịch thời gian, đổi gain và che đoạn ngắn.
    Đầu ra giữ nguyên độ dài ``len(y)`` và peak không vượt -1 dBFS.
    level="light": chỉ speed 0,90-1,10 (p=0,5) và nhiễu SNR 20-35 dB (p=0,5),
    không band-pass/reverb, dùng khi ablation cho thấy bản mạnh làm hỏng lớp happy/sad.
    """
    light = level == "light"
    out = y.astype(np.float32).copy()
    n = len(out)
    if n == 0:
        return out
    # 1) Speed perturbation: nội suy tuyến tính rồi cắt/đệm về độ dài gốc.
    if rng.random() < (0.5 if light else 0.7):
        factor = rng.uniform(0.90, 1.10) if light else rng.uniform(0.85, 1.20)
        new_len = max(1, int(round(n / factor)))
        positions = np.linspace(0, n - 1, new_len)
        resampled = np.interp(positions, np.arange(n), out).astype(np.float32)
        if new_len >= n:
            out = resampled[:n]
        else:
            out = np.concatenate([resampled, np.zeros(n - new_len, dtype=np.float32)])
    # 2) Band-pass + spectral tilt bằng FFT (bỏ qua ở mức light).
    if not light and rng.random() < 0.6:
        spectrum = np.fft.rfft(out.astype(np.float64))
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
        low_cut = rng.uniform(80.0, 500.0)
        high_cut = rng.uniform(3000.0, 7900.0)
        mask = ((freqs >= low_cut) & (freqs <= high_cut)).astype(np.float64)
        # Làm mềm biên tần số để tránh ringing mạnh.
        soft = 200.0
        mask *= 0.5 + 0.5 * np.tanh((freqs - low_cut) / soft)
        mask *= 0.5 + 0.5 * np.tanh((high_cut - freqs) / soft)
        tilt_alpha = rng.uniform(-0.5, 0.5)
        ref = 1000.0
        tilt = np.power(np.maximum(freqs, 1.0) / ref, tilt_alpha)
        tilt = tilt / max(float(np.median(tilt)), 1e-12)
        out = np.fft.irfft(spectrum * mask * tilt, n=n).astype(np.float32)
    # 3) Nhiễu nền: trắng hoặc hồng (lọc 1/f đơn giản), SNR 8-30 dB theo RMS sau lọc.
    if rng.random() < (0.5 if light else 0.8):
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) if len(out) else 0.0
        if rms > 0:
            noise_rng = np.random.default_rng(rng.randrange(1 << 30))
            noise = noise_rng.normal(0.0, 1.0, n)
            if rng.random() < 0.5:
                nf = np.fft.rfft(noise)
                f = np.maximum(np.fft.rfftfreq(n, d=1.0 / float(sr)), 20.0)
                noise = np.fft.irfft(nf / np.sqrt(f / 100.0), n=n)
            noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2))) or 1.0
            snr_db = rng.uniform(20.0, 35.0) if light else rng.uniform(8.0, 30.0)
            noise_std = rms / (10 ** (snr_db / 20.0)) * noise_rms
            out = (out + noise * (noise_std / noise_rms)).astype(np.float32)
    # 4) Reverb đơn giản: cộng bản trễ đã suy giảm (bỏ qua ở mức light).
    if not light and rng.random() < 0.4:
        delay = rng.randint(int(0.05 * sr), int(0.25 * sr))
        decay = rng.uniform(0.08, 0.30)
        echo = np.zeros_like(out)
        if 0 < delay < n:
            echo[delay:] = out[:-delay] * decay
        out = (out + echo).astype(np.float32)
    # 5) Gain, dịch chuyển, che đoạn ngắn như bản thường.
    out *= float(10 ** (rng.uniform(-4.0, 4.0) / 20.0))
    shift = rng.randint(-2400, 2400)
    if shift > 0:
        out = np.concatenate([np.zeros(shift, dtype=np.float32), out])[:n]
    elif shift < 0:
        out = np.concatenate([out[-shift:], np.zeros(-shift, dtype=np.float32)])
    if rng.random() < 0.4:
        seg = rng.randint(int(0.05 * sr), int(0.25 * sr))
        start = rng.randint(0, max(0, len(out) - seg))
        out[start:start + seg] = 0.0
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    cap = 10 ** (-1.0 / 20.0)
    if peak > cap:
        out *= cap / peak
    return out.astype(np.float32)
