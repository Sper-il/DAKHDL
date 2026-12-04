"""Unit test cho module fusion (late fusion) và demo.

Bao gồm:
  - `pair_by_label`: ghép cặp đúng label, seed tất định, xử lý lớp thiếu mẫu.
  - `fuse_probs`: tổng xác suất = 1, khớp EMOTIONS, hỗ trợ checkpoint 7 lớp.
  - `infer_num_classes`: suy đúng số lớp từ shape checkpoint.
  - Demo: tiền xử lý ảnh/audio, schema `result.json`.
  - Mel cache: ánh xạ đường dẫn cache + dataset ưu tiên `mel_path`.

⚠️ Thiết kế chuẩn của project: **7 lớp cảm xúc** (checkpoint đã train),
mel canonical `n_fft=2048` (`src/data/mel.py`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.fusion_eval import infer_num_classes, pair_by_label  # noqa: E402
from src.models.fusion import EMOTIONS, fuse_probs  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# pair_by_label
# ─────────────────────────────────────────────────────────────────────────────
def _fake_df(n_per_label: int, labels=range(7)) -> pd.DataFrame:
    rows = []
    for lab in labels:
        for k in range(n_per_label):
            rows.append({"filepath": f"f_{lab}_{k}.wav", "label": int(lab)})
    return pd.DataFrame(rows)


def test_pair_by_label_matches_labels():
    face = _fake_df(5)
    audio = _fake_df(3)
    pairs, meta = pair_by_label(face, audio, seed=42)
    # mỗi mẫu mặt (7 lớp × 5) ghép với 1 mẫu tiếng cùng label
    assert len(pairs) == 7 * 5
    # mỗi cặp phải cùng label
    for _, row in pairs.iterrows():
        assert face.iloc[row["face_idx"]]["label"] == \
            audio.iloc[row["audio_idx"]]["label"]
    assert meta["pairing"] == "random_same_label"
    assert meta["n_pairs"] == 7 * 5
    assert meta["seed"] == 42


def test_pair_by_label_is_deterministic():
    face = _fake_df(4)
    audio = _fake_df(4)
    p1, _ = pair_by_label(face, audio, seed=7)
    p2, _ = pair_by_label(face, audio, seed=7)
    pd.testing.assert_frame_equal(p1, p2)
    # seed khác -> khác kết quả (xác suất rất cao là khác)
    p3, _ = pair_by_label(face, audio, seed=8)
    assert not p1.equals(p3)


def test_pair_by_label_skips_missing_class():
    """Lớp không có mẫu tiếng thì bỏ qua và ghi vào metadata."""
    face = _fake_df(3)
    audio = _fake_df(2, labels=[0, 1, 2, 3, 4])
    pairs, meta = pair_by_label(face, audio, seed=1)
    assert meta["n_pairs"] == len(pairs)
    # các lớp 5, 6 không có audio -> phải bị skip
    assert len(pairs) == 5 * 3
    assert meta["skipped_by_label"]


def test_pair_by_label_respects_n_pairs():
    face = _fake_df(10)
    audio = _fake_df(10)
    pairs, meta = pair_by_label(face, audio, seed=42, n_pairs=25)
    assert len(pairs) == 25
    assert meta["n_pairs"] == 25


# ─────────────────────────────────────────────────────────────────────────────
# fuse_probs
# ─────────────────────────────────────────────────────────────────────────────
def test_fuse_probs_sums_to_one():
    rng = np.random.default_rng(0)
    pf = rng.random((7, 10)).astype(np.float32)
    pa = rng.random((7, 10)).astype(np.float32)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    assert fused.shape == (7, 10)
    np.testing.assert_allclose(fused.sum(axis=-1), np.ones(7), rtol=1e-5)


def test_fuse_probs_weighted_endpoints():
    """w_face=1 -> kết quả phải bằng phân bố mặt (đã chuẩn hóa)."""
    rng = np.random.default_rng(1)
    pf = rng.random(7).astype(np.float32)
    pa = rng.random(7).astype(np.float32)
    fused = fuse_probs(pf, pa, 1.0, 0.0)
    np.testing.assert_allclose(fused, pf / pf.sum(), rtol=1e-5)


def test_fuse_probs_handles_7_class_checkpoint():
    """Checkpoint 7 lớp phải được giữ nguyên, không lỗi."""
    pf = np.array([0.7, 0.1, 0.1, 0.05, 0.03, 0.01, 0.01], dtype=np.float32)
    pa = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.02], dtype=np.float32)
    fused = fuse_probs(pf, pa, 0.5, 0.5)
    assert fused.shape[-1] == 7
    assert abs(float(fused.sum()) - 1.0) < 1e-5


def test_emotions_has_7_entries():
    """Project chốt 7 lớp cảm xúc (khớp checkpoint đã train)."""
    assert len(EMOTIONS) == 7
    assert len(set(EMOTIONS)) == 7


# ─────────────────────────────────────────────────────────────────────────────
# infer_num_classes
# ─────────────────────────────────────────────────────────────────────────────
def test_infer_num_classes_face():
    state = {"backbone.fc.weight": torch.zeros(7, 2048)}
    assert infer_num_classes(state, "face") == 7


def test_infer_num_classes_audio():
    state = {"head.5.weight": torch.zeros(7, 128)}
    assert infer_num_classes(state, "audio") == 7


def test_infer_num_classes_from_wrapper_dict():
    state = {"model": {"head.5.weight": torch.zeros(7, 256)}}
    assert infer_num_classes(state, "audio") == 7


def test_infer_num_classes_raises_on_empty():
    with pytest.raises(ValueError):
        infer_num_classes({}, "face")


# ─────────────────────────────────────────────────────────────────────────────
# Demo preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def test_demo_preprocess_image_shape(tmp_path):
    from PIL import Image

    from src.demo.__main__ import _doc_anh_mat

    p = tmp_path / "a.png"
    Image.fromarray(np.zeros((100, 80), dtype=np.uint8)).save(p)
    t = _doc_anh_mat(p)
    assert tuple(t.shape) == (48, 48)
    assert 0.0 <= float(t.min()) and float(t.max()) <= 1.0


def test_demo_preprocess_audio_shape(tmp_path):
    import soundfile as sf

    from src.demo.__main__ import _doc_mel_tu_wav

    p = tmp_path / "a.wav"
    sf.write(str(p), np.zeros(16000 * 2, dtype=np.float32), 16000)
    t = _doc_mel_tu_wav(p)
    assert tuple(t.shape) == (128, 128)


def test_demo_preprocess_audio_pads_short(tmp_path):
    """Âm 1 giây: im lặng phải là -80 dB, phần pad cuối theo chuẩn checkpoint = 0 dB.

    Chuẩn gốc (`src/data/make_processed.py` lúc train): sóng âm pad về 4 s →
    mel 126 cột → pad thêm 2 cột ở mức mel bằng 0 dB (đúng checkpoint đã train).
    """
    import soundfile as sf

    from src.demo.__main__ import _doc_mel_tu_wav

    p = tmp_path / "short.wav"
    # 1 giây tone 440 Hz biên độ 0,5 (không phải file im lặng hoàn toàn)
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    sf.write(str(p), (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 16000)
    mel = _doc_mel_tu_wav(p)
    assert tuple(mel.shape) == (128, 128)
    # đầu file (giọng nói) phải có dB gần 0
    assert float(mel[:, :20].max()) > -10.0
    # vùng im lặng (sau ~32 frame) phải là -80 dB
    assert float(mel[:, 40:126].max()) <= -79.0
    # 2 cột pad cuối theo chuẩn checkpoint = 0 dB
    np.testing.assert_allclose(mel[:, 126:], 0.0, atol=1e-5)


def test_demo_build_index_html_offline(tmp_path):
    """index.html phải offline 100%: không CDN, có CSS inline."""
    from src.evaluation.visualize_html import build_demo_page

    ket_qua = {
        "emotion": "happy", "emotion_vi": "Vui vẻ", "confidence": 0.87,
        "probs_fused": [0.1] * 7, "w_face": 0.5, "w_audio": 0.5,
        "class_names": ["angry", "disgust", "fear", "happy", "sad",
                        "surprise", "neutral"],
        "inference_time_ms": 42.0,
    }
    out = tmp_path / "index.html"
    build_demo_page(ket_qua, out)
    html = out.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "<style>" in html
    # tên lớp (tiếng Anh) phải xuất hiện trong bảng phân bố xác suất
    assert "happy" in html
    assert "neutral" in html


def test_demo_run_demo_requires_at_least_one_modality():
    """CLI phải yêu cầu ít nhất 1 nhánh (--no-face hoặc --no-audio)."""
    from src.demo.__main__ import main

    # không có ảnh và không có âm -> lỗi tham số
    assert main([]) == 2


# ─────────────────────────────────────────────────────────────────────────────
# Mel cache
# ─────────────────────────────────────────────────────────────────────────────
def test_build_mel_cache_mel_path_mapping():
    from src.data.build_mel_cache import mel_path_for

    p = mel_path_for("data/processed/audio_wav_10k/train/x.wav", "cache_root")
    assert p.endswith("train/x.npy")
    assert "cache_root" in p


def test_build_mel_cache_dung_chuan_canonical():
    """Mel cache phải dùng n_fft=2048 — khớp checkpoint (D-19)."""
    from src.data import build_mel_cache

    assert build_mel_cache.N_FFT == 2048
    assert build_mel_cache.HOP_LENGTH == 512


def test_audio_dataset_prefers_mel_path(tmp_path):
    """Dataset phải dùng cột `mel_path` khi có, và WAV gốc cho waveform mode."""
    from src.data.audio_dataset import AudioDataset

    # tạo file .npy thật để dataset đọc được
    mel = np.zeros((128, 128), dtype=np.float32)
    npy = tmp_path / "b.npy"
    np.save(npy, mel)

    csv = tmp_path / "a.csv"
    pd.DataFrame({"filepath": ["a.wav"], "mel_path": [str(npy)],
                  "label": [0]}).to_csv(csv, index=False)
    ds = AudioDataset(str(csv))
    assert "mel_path" in ds.df.columns
    item = ds[0]
    assert tuple(item["mel"].shape) == (1, 128, 128)


def test_audio_dataset_falls_back_to_filepath(tmp_path):
    """Không có cột mel_path thì phải đọc WAV gốc."""
    import soundfile as sf

    from src.data.audio_dataset import AudioDataset

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(16000 * 4, dtype=np.float32), 16000)
    csv = tmp_path / "a.csv"
    pd.DataFrame({"filepath": [str(wav)], "label": [0]}).to_csv(csv, index=False)
    ds = AudioDataset(str(csv))
    item = ds[0]
    assert tuple(item["mel"].shape) == (1, 128, 128)


def test_audio_dataset_mel_dung_chuan_canonical(tmp_path):
    """WAV → mel trong dataset phải qua `src.data.mel` (nguồn sự thật duy nhất)."""
    import soundfile as sf

    from src.data.audio_dataset import AudioDataset
    from src.data.mel import wav_sang_mel_128

    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(16000 * 4, dtype=np.float32), 16000)
    csv = tmp_path / "a.csv"
    pd.DataFrame({"filepath": [str(wav)], "label": [0]}).to_csv(csv, index=False)

    item = AudioDataset(str(csv))[0]
    mel_ds = item["mel"].numpy()[0]

    y, _ = sf.read(str(wav), dtype="float32")
    mel_ref = wav_sang_mel_128(y, 16000)
    mean, std = float(mel_ref.mean()), float(mel_ref.std()) + 1e-6
    mel_ref = (mel_ref - mean) / std

    np.testing.assert_allclose(mel_ds, mel_ref.astype(np.float32), atol=1e-5)
