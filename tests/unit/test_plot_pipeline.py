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


# ----------------------------------------------------------------- layout
def _do_bbox_text(ax) -> list[tuple[float, float, float, float, str]]:
    """BBox (x0, y0, x1, y1) của mọi Text trong axes, đơn vị data coords."""
    out = []
    for t in ax.texts:
        try:
            bb = t.get_window_extent()
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        inv = ax.transData.inverted()
        (x0, y0) = inv.transform((bb.x0, bb.y0))
        (x1, y1) = inv.transform((bb.x1, bb.y1))
        out.append((x0, y0, x1, y1, t.get_text()))
    return out


def _ve_va_do(ve_ham, tmp_path, ten):
    """Chạy hàm vẽ với `plt` bị chặn để lấy axes, rồi đo bbox text.

    Hàm vẽ gọi `plt.subplots()` + `savefig` + `plt.close()`. Ta chặn
    `savefig`/`close` để giữ axes sống, đo được bbox rồi mới đóng.
    """
    import matplotlib.pyplot as plt

    real_close = plt.close
    giữ = []

    def fake_close(*a, **k):
        return None

    plt.close = fake_close
    try:
        ve_ham(tmp_path / f"{ten}.png", dpi=80)
        # axes vừa tạo là axes hiện hành
        ax = plt.gcf().axes[-1]
        giữ.append((ax, _do_bbox_text(ax)))
    finally:
        plt.close = real_close
        plt.close("all")
    return giữ[0]


def test_text_khong_tran_ra_ngoi_khung_hinh(tmp_path):
    """Mọi dòng chữ phải nằm trong khung axes (không tràn ra ngoài)."""
    for ten, fn in (("audio", plot_pipeline.draw_audio), ("face", plot_pipeline.draw_face)):
        ax, bounds = _ve_va_do(fn, tmp_path, ten)
        assert bounds, f"{ten}: không đo được text nào"
        for x0, y0, x1, y1, txt in bounds:
            assert x0 >= -0.02, f"{ten}: text '{txt}' tràn mép trái ({x0:.3f})"
            assert x1 <= 1.02, f"{ten}: text '{txt}' tràn mép phải ({x1:.3f})"
            assert y0 >= -0.02, f"{ten}: text '{txt}' tràn mép dưới ({y0:.3f})"
            assert y1 <= 1.02, f"{ten}: text '{txt}' tràn mép trên ({y1:.3f})"


def test_text_khong_tran_ra_ngoai_hoi(tmp_path):
    """Chữ gắn với hộp phải nằm trọn trong hộp (không lấn ra viền)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    real_close = plt.close
    try:
        for ten, fn in (("audio", plot_pipeline.draw_audio), ("face", plot_pipeline.draw_face)):
            plt.close = lambda *a, **k: None
            fn(tmp_path / f"{ten}.png", dpi=80)
            ax = plt.gcf().axes[-1]
            inv = ax.transData.inverted()
            hộp = [p for p in ax.patches if isinstance(p, FancyBboxPatch)]

            def _bb(o):
                b = o.get_window_extent()
                (x0, y0) = inv.transform((b.x0, b.y0))
                (x1, y1) = inv.transform((b.x1, b.y1))
                return x0, y0, x1, y1

            vi_pham = []
            for t in ax.texts:
                if not t.get_text():
                    continue
                x0, y0, x1, y1 = _bb(t)
                cx = (x0 + x1) / 2
                # hộp mà text "thuộc về": có cột ngang chứa cx VÀ text nằm trong
                # (hoặc sát mép) khoảng dọc của hộp
                chua = None
                for p in hộp:
                    px0, py0, px1, py1 = _bb(p)
                    if px0 <= cx <= px1 and py0 - 0.012 <= y0 and y1 <= py1 + 0.012:
                        chua = (px0, py0, px1, py1)
                        break
                if chua is None:
                    continue  # text nằm ngoài mọi hộp (tiêu đề khung, chú thích) → OK
                px0, py0, px1, py1 = chua
                if y0 < py0 - 0.002 or y1 > py1 + 0.002:
                    vi_pham.append((t.get_text()[:50], round(py0, 4), round(y0, 4),
                                    round(y1, 4), round(py1, 4)))
            assert not vi_pham, (
                f"{ten}: {len(vi_pham)} dòng chữ lấn ra ngoài hộp — {vi_pham[:3]}"
            )
    finally:
        plt.close = real_close
        plt.close("all")


def test_khoang_cach_dong_du_phu_khop_chi_cao_ho():
    """`lh` (khoảng cách dòng) phải đủ lớn để các dòng chữ không dính nhau."""
    import inspect
    import re

    src = inspect.getsource(plot_pipeline._box)
    m = re.search(r"lh=([0-9.]+)", src)
    assert m, "không tìm thấy giá trị mặc định của lh"
    assert float(m.group(1)) >= 0.025, f"lh quá nhỏ: {m.group(1)}"


def test_box_dung_pad_top_va_lh():
    """Hộp phải có padding trên + khoảng cách dòng để text không tràn."""
    import inspect

    src = inspect.getsource(plot_pipeline._box)
    assert "pad_top" in src
    assert "y + h - pad_top" in src, "tiêu đề phải neo theo pad_top từ mép trên hộp"
    assert "y_first = y + h - pad_top - 0.030" in src, "dòng đầu phải nằm dưới tiêu đề"


def test_mui_ten_khong_cat_thanh_hoi():
    """Mũi tên không được vẽ đè lên text (z-order thấp hơn text)."""
    import inspect

    src = inspect.getsource(plot_pipeline._arrow)
    assert "zorder=1" in src, "mũi tên phải có zorder thấp để nằm dưới text (zorder=3)"
    src_box = inspect.getsource(plot_pipeline._box)
    assert "zorder=3" in src_box, "text phải có zorder cao hơn mũi tên"


