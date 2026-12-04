"""Unit test cho `src/evaluation/plot_pipeline.py` — vẽ sơ đồ luồng xử lý dữ liệu.

Kiểm tra:
  - Hàm `draw_audio` / `draw_face` sinh file PNG không rỗng, đúng kích thước.
  - Hình chứa các nhãn bắt buộc (khớp tham số thật trong code/config).
  - CLI `python -m src.evaluation.plot_pipeline` chạy được.

Nguyên tắc test: không dùng dữ liệu thật — chỉ dựng hình trong `tmp_path`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
torch = pytest.importorskip("torch")

from src.evaluation import plot_pipeline


def _kich_thuoc_png(path: Path) -> tuple[int, int]:
    """Đọc kích thước (rộng, cao) của PNG mà không cần Pillow."""
    import struct

    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "không phải file PNG hợp lệ"
    # IHDR: 8 byte signature + 4 length + 4 type + width(4) + height(4)
    width, height = struct.unpack(">II", raw[16:24])
    return width, height


def test_draw_audio_sinh_png(tmp_path):
    out = tmp_path / "audio.png"
    plot_pipeline.draw_audio(out, dpi=80)
    assert out.exists()
    assert out.stat().st_size > 5_000, "PNG quá nhỏ — có thể vẽ hụt"
    w, h = _kich_thuoc_png(out)
    assert w > 800 and h > 600, f"kích thước PNG không hợp lý: {w}x{h}"


def test_draw_face_sinh_png(tmp_path):
    out = tmp_path / "face.png"
    plot_pipeline.draw_face(out, dpi=80)
    assert out.exists()
    assert out.stat().st_size > 5_000, "PNG quá nhỏ — có thể vẽ hụt"
    w, h = _kich_thuoc_png(out)
    assert w > 800 and h > 500, f"kích thước PNG không hợp lý: {w}x{h}"


def test_hinh_audio_chua_tham_so_mel_dung():
    """Sơ đồ phải nêu đúng tham số mel canonical (D-19: n_fft=2048)."""
    src = Path(plot_pipeline.__file__).read_text(encoding="utf-8")
    assert "n_fft=2048" in src
    assert "hop=512" in src
    assert "n_mels=128" in src
    assert "top_db=80" in src


def test_hinh_audio_chua_buoc_split_theo_speaker():
    """Sơ đồ phải nêu rõ split theo speaker (chống leakage)."""
    src = Path(plot_pipeline.__file__).read_text(encoding="utf-8")
    assert "SPEAKER" in src
    assert "SEED = 42" in src


def test_hinh_nho_zscore_per_sample():
    """Sơ đồ phải nêu z-score per-sample (không phải thống kê toàn tập)."""
    src = Path(plot_pipeline.__file__).read_text(encoding="utf-8")
    assert "PER-SAMPLE" in src
    assert "rò rỉ thống kê" in src


def test_kiem_tra_kien_truc_cnn_khop_code():
    """Sơ đồ phải khớp số kênh của AudioCNN trong `src/models/architectures.py`."""
    from src.models.architectures import AudioCNN

    model = AudioCNN(num_classes=7, dropout=0.45)
    # 4 khối conv + GAP -> đầu ra [B, 256, 1, 1]
    out = model.features(torch.zeros(1, 1, 128, 128))
    assert out.shape == (1, 256, 1, 1), f"shape feature không đúng: {out.shape}"

    head_linears = [m for m in model.head if isinstance(m, torch.nn.Linear)]
    assert len(head_linears) == 2, "head phải có 2 lớp Linear (256→128→7)"
    assert head_linears[0].in_features == 256 and head_linears[0].out_features == 128
    assert head_linears[1].in_features == 128 and head_linears[1].out_features == 7


def test_cli_plot_pipeline(tmp_path):
    """CLI sinh được cả 2 hình vào thư mục đích."""
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "src.evaluation.plot_pipeline",
         "--branch", "both", "--out-dir", str(tmp_path), "--dpi", "80"],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"CLI lỗi: {r.stderr[-800:]}"
    assert (tmp_path / "data_pipeline_audio.png").exists()
    assert (tmp_path / "data_pipeline_face.png").exists()
