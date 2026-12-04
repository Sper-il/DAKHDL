"""Hàm chuẩn hóa Mel-spectrogram — **nguồn sự thật duy nhất** cho toàn project.

⚠️ Lý do tồn tại (2026-12-04, D-19):
Trước đây repo có **2 quy ước mel xung đột**, đo trực tiếp trên
`data/processed/demo/voice_01_label6.wav`:

| Nguồn                                | Thư viện            | min dB  | Đánh giá              |
|--------------------------------------|---------------------|---------|-----------------------|
| `src/data/make_processed.py`         | librosa             | -80,0   | ✅ nguồn của checkpoint |
| `web/src/utils/melSpectrogram128.ts`  | librosa             | -80,0   | ✅ khớp tuyệt đối      |
| `scripts/prepare_datviet.py`         | torchaudio          | -61,9   | ❌ LỆCH — dùng torchaudio |

Mel sai quy ước làm model hỏng **âm thầm** — không lỗi, không crash, chỉ accuracy rớt.
Vì vậy mọi đường sinh mel trong repo đều phải gọi hàm ở đây.

**Chuẩn librosa** (khớp checkpoint + web client):
- `librosa.feature.melspectrogram(y, sr=16000, n_fft=2048, hop_length=512, n_mels=128)`
- `librosa.power_to_db(..., ref=np.max, top_db=80)` → dB trong khoảng [-80, 0]
- Cắt/pad theo trục thời gian về đúng 128 cột.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "TAN_SO_LAY_MAU",
    "KICH_THUOC_PHO_MEL",
    "SO_KHUNG_MEL",
    "chuan_hoa_mel_128",
    "wav_sang_mel_128",
]

TAN_SO_LAY_MAU = 16_000      # Hz
KICH_THUOC_PHO_MEL = 128     # số dải mel
SO_KHUNG_MEL = 128           # số cột thời gian
DO_DAI_MEL = 4.0             # giây — khớp checkpoint audio


def _nap_chieu_thoi_gian(pho_mel: np.ndarray, so_cot: int = SO_KHUNG_MEL) -> np.ndarray:
    """Cắt hoặc pad trục thời gian về đúng `so_cot` cột (pad bằng 0 dB = im lặng)."""
    if pho_mel.shape[1] < so_cot:
        pho_mel = np.pad(pho_mel, ((0, 0), (0, so_cot - pho_mel.shape[1])))
    else:
        pho_mel = pho_mel[:, :so_cot]
    return pho_mel


def chuan_hoa_mel_128(pho_mel: np.ndarray) -> np.ndarray:
    """Chuẩn hóa phổ mel thô (năng lượng) thành log-mel dB 128x128.

    Args:
        pho_mel: mảng `n_mels x so_khung` (năng lượng, chưa đổi sang dB).

    Returns:
        Mảng float32 `128 x 128`, giá trị trong khoảng **[-80, 0] dB**.
    """
    import librosa

    # GIỮ float32 như pipeline gốc — ép float64 làm lệch ~7,6e-06 dB so với
    # checkpoint (đủ nhỏ để không ảnh hưởng, nhưng nằm trong biên nhiễu nên
    # tránh để kết quả tái lập hoàn toàn giống bản gốc).
    mel_db = librosa.power_to_db(
        np.asarray(pho_mel, dtype=np.float32),
        ref=np.max,
        top_db=80,
    ).astype(np.float32)
    return _nap_chieu_thoi_gian(mel_db)


def wav_sang_mel_128(
    mang_song: np.ndarray,
    tan_so: int = TAN_SO_LAY_MAU,
    do_dai_giay: float = DO_DAI_MEL,
) -> np.ndarray:
    """Chuyển sóng âm 1D → log-mel dB 128x128 theo **chuẩn librosa**.

    Áp dụng đúng pipeline của checkpoint audio:
    resample về 16 kHz → cắt/pad về `do_dai_giay` giây → mel (n_fft=2048, hop=512,
    n_mels=128) → dB (ref=max, top_db=80) → cắt/pad 128 cột.

    Args:
        mang_song: sóng âm 1D float32 trong khoảng [-1, 1].
        tan_so: tần số lấy mẫu gốc của sóng âm.
        do_dai_giay: độ dài đoạn âm thanh (mặc định 4,0 s — khớp checkpoint).

    Returns:
        Mảng float32 `128 x 128` trong khoảng [-80, 0] dB.
    """
    import librosa

    y = np.asarray(mang_song, dtype=np.float32).reshape(-1)
    if tan_so != TAN_SO_LAY_MAU:
        y = librosa.resample(y, orig_sr=tan_so, target_sr=TAN_SO_LAY_MAU)

    do_dai_mau = int(do_dai_giay * TAN_SO_LAY_MAU)
    y = np.pad(y, (0, max(0, do_dai_mau - len(y))))[:do_dai_mau]

    pho_mel = librosa.feature.melspectrogram(
        y=y,
        sr=TAN_SO_LAY_MAU,
        n_fft=2048,
        hop_length=512,
        n_mels=KICH_THUOC_PHO_MEL,
    )
    return chuan_hoa_mel_128(pho_mel)
