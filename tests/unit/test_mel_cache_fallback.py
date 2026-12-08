"""Kiểm tra fallback cache mel (D-24, 2026-12-08).

Bối cảnh: trên Colab, `build_mel_cache` có thể bị ngắt giữa chừng -> manifest
`_mel.csv` vẫn được ghi với cột `mel_path` đầy đủ nhưng file `.npy` chưa tạo.
`AudioDataset` trước đây gọi `np.load` -> `FileNotFoundError` -> **hỏng cả run
train** (baseline/final/tuning audio đều fail với `SystemExit: code 1`).

Các test ở đây:
  1. `.npy` tồn tại -> nạp cache, không đụng WAV gốc.
  2. `.npy` thiếu -> fallback trích lại từ WAV gốc, **không crash**.
  3. Fallback cho kết quả **khớp** cache (cùng chuẩn mel canonical).
  4. `.npy` hỏng (file rỗng / hỏng) -> cũng fallback, không crash.
  5. `mel_path_for` luôn trả về đường dẫn **tương đối** POSIX
     (manifest sinh trên Windows phải chạy được trên Colab Linux).
  6. `build_cache` ghi cột `mel_ok` đánh dấu dòng nào thực sự có `.npy`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

soundfile = pytest.importorskip("soundfile")
librosa = pytest.importorskip("librosa")

from src.data.audio_dataset import AudioDataset  # noqa: E402
from src.data.build_mel_cache import mel_path_for  # noqa: E402


def _viet_wav(path, seed: int = 0, giay: float = 4.0):
    """Ghi file WAV 16 kHz mono giả (như dữ liệu audio thật)."""
    rng = np.random.default_rng(seed)
    y = (rng.standard_normal(int(16000 * giay)) * 0.1).astype(np.float32)
    soundfile.write(str(path), y, 16000)
    return y


def _mel_chuan_hoa(mel):
    """Chuẩn hóa mel giống hệt `AudioDataset._load_mel`.

    Thứ tự đúng: cắt/pad về 128 cột **trước**, rồi mới chuẩn hóa mean/std.
    """
    mel = mel.astype(np.float32)
    if mel.shape[1] < 128:
        mel = np.pad(mel, ((0, 0), (0, 128 - mel.shape[1])))
    else:
        mel = mel[:, :128]
    mean, std = float(mel.mean()), float(mel.std()) + 1e-6
    return ((mel - mean) / std).astype(np.float32)


@pytest.fixture()
def du_lieu_mel(tmp_path):
    """Tạo: 1 WAV gốc + cache `.npy` tương ứng + manifest có cột `mel_path`."""
    wav_dir = tmp_path / "data" / "processed" / "audio_wav_hq" / "train"
    wav_dir.mkdir(parents=True)
    wav = wav_dir / "train_0_00000.wav"
    y = _viet_wav(wav)

    cache_dir = tmp_path / "data" / "processed" / "audio_mel_cache" / "train"
    cache_dir.mkdir(parents=True)
    npy = cache_dir / "train_0_00000.npy"

    mel_raw = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=16000, n_mels=128),
        ref=np.max, top_db=80).astype(np.float32)
    mel = _mel_chuan_hoa(mel_raw)
    np.save(npy, mel)

    csv = tmp_path / "manifest_mel.csv"
    pd.DataFrame({
        "filepath": [str(wav)],
        "mel_path": [str(npy)],
        "label": [0],
    }).to_csv(csv, index=False)
    return {"wav": wav, "npy": npy, "csv": csv, "mel": mel, "y": y}


# ---------------------------------------------------------------- test (1)

def test_cache_npy_ton_tai_duoc_dung(du_lieu_mel):
    """(1) Cache `.npy` hợp lệ -> nạp thẳng, giá trị khớp."""
    ds = AudioDataset(str(du_lieu_mel["csv"]), mode="mel")
    mel = ds[0]["mel"].numpy()[0]
    assert mel.shape == (128, 128)
    np.testing.assert_allclose(mel, du_lieu_mel["mel"], atol=1e-5)
    assert not ds._warned_missing_npy, "không được cảnh báo khi cache hợp lệ"


# ---------------------------------------------------------------- test (2)

def test_npy_thieu_fallback_wav_khong_crash(du_lieu_mel):
    """(2) `.npy` thiếu -> fallback WAV gốc, KHÔNG crash (trước đây crash)."""
    du_lieu_mel["npy"].unlink()
    ds = AudioDataset(str(du_lieu_mel["csv"]), mode="mel")
    mel = ds[0]["mel"].numpy()[0]
    assert mel.shape == (128, 128)
    assert np.isfinite(mel).all()
    assert ds._warned_missing_npy, "phải cảnh báo 1 lần"


# ---------------------------------------------------------------- test (3)

def test_fallback_khop_cache(du_lieu_mel):
    """(3) Fallback từ WAV cho kết quả khớp cache (cùng chuẩn mel).

    Lệch cho phép ~1e-2: WAV lưu dạng PCM nên đọc lại từ file có sai số
    lượng tử hóa so với mảng float32 gốc. Khác biệt này là bản chất của I/O,
    không phải lỗi thuật toán — chuẩn mel vẫn giống hệt (D-19).
    """
    du_lieu_mel["npy"].unlink()
    ds = AudioDataset(str(du_lieu_mel["csv"]), mode="mel")
    mel = ds[0]["mel"].numpy()[0]
    np.testing.assert_allclose(mel, du_lieu_mel["mel"], atol=1e-2)


# ---------------------------------------------------------------- test (4)

def test_npy_hong_fallback_khong_crash(du_lieu_mel):
    """(4) `.npy` hỏng (rỗng) -> cũng fallback, không crash."""
    du_lieu_mel["npy"].write_bytes(b"")
    ds = AudioDataset(str(du_lieu_mel["csv"]), mode="mel")
    mel = ds[0]["mel"].numpy()[0]
    assert mel.shape == (128, 128)
    assert np.isfinite(mel).all()


# ---------------------------------------------------------------- test (5)

@pytest.mark.parametrize("raw", [
    "E:/DAKHDL/data/processed/audio_wav_hq/train/train_0_00000.wav",
    "data/processed/audio_wav_hq/train/train_0_00000.wav",
    "audio_wav_hq/train/train_0_00000.wav",
])
def test_mel_path_luon_tuong_hoi_posix(raw):
    """(5) `mel_path_for` luôn trả đường dẫn tương đối POSIX."""
    out = mel_path_for(raw, "data/processed/audio_mel_cache")
    assert out == "data/processed/audio_mel_cache/train/train_0_00000.npy"
    assert "\\" not in out, "không được chứa dấu \\ (Windows separator)"
    assert not out.startswith("/"), "không được là đường dẫn tuyệt đối"


# ---------------------------------------------------------------- test (6)

def test_build_cache_ghi_cot_mel_ok(tmp_path):
    """(6) `build_cache` ghi cột `mel_ok` đánh dấu dòng có/không có `.npy`."""
    from src.data.build_mel_cache import build_cache

    wav_dir = tmp_path / "data" / "processed" / "audio_wav_hq" / "train"
    wav_dir.mkdir(parents=True)
    wav = wav_dir / "train_0_00000.wav"
    _viet_wav(wav)

    csv = tmp_path / "split.csv"
    pd.DataFrame({"filepath": [str(wav)], "label": [0]}).to_csv(csv, index=False)

    cache_root = tmp_path / "cache"
    build_cache([str(csv)], cache_root, workers=1)

    out_csv = tmp_path / "split_mel.csv"
    assert out_csv.exists(), "phải tạo manifest _mel.csv"
    df = pd.read_csv(out_csv)
    assert "mel_path" in df.columns
    assert "mel_ok" in df.columns, "phải có cột mel_ok"
    assert bool(df["mel_ok"].iloc[0]) is True, "cache vừa tạo thì mel_ok=True"
