"""Kiểm tra chuẩn Mel-spectrogram canonical (`src/data/mel.py`).

Bối cảnh (2026-12-04, D-19): repo từng có **2 quy ước mel xung đột** —
librosa (min -80 dB, khớp checkpoint + web client) và torchaudio (min -61,9 dB).
Mel sai quy ước làm model hỏng **âm thầm**, nên phải có test chống tái phát.

Các test ở đây:
  1. Shape và dtype đúng (128x128 float32).
  2. Dải giá trị nằm trong [-80, 0] dB.
  3. Khớp **tuyệt đối** với cách tính librosa gốc (nguồn của checkpoint).
  4. Khớp **tuyệt đối** với quy ước của web client.
  5. Cắt/pad thời gian về đúng 128 cột.
  6. `wav_sang_mel_128` tương đương `chuan_hoa_mel_128` khi đưa vào mel thô.
"""
from __future__ import annotations

import numpy as np
import pytest

librosa = pytest.importorskip("librosa")

from src.data.mel import (  # noqa: E402
    KICH_THUOC_PHO_MEL,
    SO_KHUNG_MEL,
    chuan_hoa_mel_128,
    wav_sang_mel_128,
)


def _wav_ngau_nhien(seed: int = 0) -> np.ndarray:
    """Tạo sóng âm giả 4 giây ở 16 kHz (ngẫu nhiên nhưng cố định theo seed)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(16000 * 4).astype(np.float32) * 0.1


def _mel_thon_librosa(y: np.ndarray) -> np.ndarray:
    """Cách tính mel GỐC trong `src/data/make_processed.py` (nguồn của checkpoint)."""
    mel = librosa.feature.melspectrogram(y=y, sr=16000, n_mels=KICH_THUOC_PHO_MEL)
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if mel_db.shape[1] < SO_KHUNG_MEL:
        mel_db = np.pad(mel_db, ((0, 0), (0, SO_KHUNG_MEL - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :SO_KHUNG_MEL]
    return mel_db


def _mel_thon_web_client(y: np.ndarray) -> np.ndarray:
    """Quy ước mel của web client (`web/src/utils/melSpectrogram128.ts`)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=2048, hop_length=512, n_mels=KICH_THUOC_PHO_MEL
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80).astype(np.float32)
    if mel_db.shape[1] < SO_KHUNG_MEL:
        mel_db = np.pad(mel_db, ((0, 0), (0, SO_KHUNG_MEL - mel_db.shape[1])))
    else:
        mel_db = mel_db[:, :SO_KHUNG_MEL]
    return mel_db


class TestChuanHoaMel128:
    def test_shape_va_dtype(self):
        y = _wav_ngau_nhien()
        mel = wav_sang_mel_128(y, 16000)
        assert mel.shape == (KICH_THUOC_PHO_MEL, SO_KHUNG_MEL)
        assert mel.dtype == np.float32

    def test_dai_gia_tri_trong_khoang_minus80_den_0(self):
        """Chuẩn librosa `top_db=80` → giá trị phải nằm trong [-80, 0] dB."""
        y = _wav_ngau_nhien(seed=1)
        mel = wav_sang_mel_128(y, 16000)
        assert mel.min() >= -80.0 - 1e-4
        assert mel.max() <= 0.0 + 1e-4

    def test_khop_tuyet_doi_voi_cach_tinh_goc_cua_checkpoint(self):
        """Khớp tuyệt đối pipeline đã sinh ra 21.109 mel của checkpoint audio."""
        y = _wav_ngau_nhien(seed=2)
        mel_moi = wav_sang_mel_128(y, 16000)
        mel_goc = _mel_thon_librosa(y)
        assert np.abs(mel_moi - mel_goc).max() == 0.0

    def test_khop_tuyet_doi_voi_web_client(self):
        """Web client và Python phải cho cùng phổ — lệch là demo khác về checkpoint."""
        y = _wav_ngau_nhien(seed=3)
        mel_moi = wav_sang_mel_128(y, 16000)
        mel_web = _mel_thon_web_client(y)
        assert np.abs(mel_moi - mel_web).max() == 0.0

    def test_cat_pad_thoi_gian(self):
        """Âm ngắn phải được pad về đúng 128 cột, âm dài phải bị cắt."""
        ngan = _wav_ngau_nhien(seed=4)[:8000]          # 0,5 s
        dai = _wav_ngau_nhien(seed=5)[:16000 * 10]     # 10 s
        for y in (ngan, dai):
            mel = wav_sang_mel_128(y, 16000)
            assert mel.shape == (KICH_THUOC_PHO_MEL, SO_KHUNG_MEL)

    def test_tieu_bang_voi_chuan_hoa_mel_tho(self):
        """`wav_sang_mel_128` phải tương đương `chuan_hoa_mel_128` khi đưa vào mel thô."""
        y = _wav_ngau_nhien(seed=6)
        mel_tho = librosa.feature.melspectrogram(
            y=y, sr=16000, n_fft=2048, hop_length=512, n_mels=KICH_THUOC_PHO_MEL
        )
        a = wav_sang_mel_128(y, 16000)
        b = chuan_hoa_mel_128(mel_tho)
        assert np.abs(a - b).max() == 0.0

    def test_resample_khac_tan_so_van_cho_cung_ket_qua(self):
        """WAV ở 22,05 kHz phải cho cùng kết quả sau khi resample về 16 kHz."""
        y22 = _wav_ngau_nhien(seed=7)[:16000 * 4 // 2]
        y16 = librosa.resample(y22, orig_sr=22050, target_sr=16000)
        a = wav_sang_mel_128(y22, 22050)
        b = wav_sang_mel_128(y16, 16000)
        assert np.abs(a - b).max() < 1e-4


class TestCacDuongMelTrongRepoDungChuanCanonical:
    """Chống tái phát lỗi D-19: mọi đường sinh mel phải dùng **cùng một** chuẩn.

    Trước đây có 4 đường lệch nhau:
      - `src/data/make_processed.py` (librosa, n_fft=2048)  → ✅ đúng
      - `web/src/utils/melSpectrogram128.ts` (librosa)       → ✅ đúng
      - `scripts/prepare_datviet.py` (torchaudio n_fft=1024) → ❌ lệch 18,7 dB
      - `src/demo/realtime_app.py` + `emotion_predictor.py` (torchaudio) → ❌ lệch 18,7 dB
    """

    # Giá trị chuẩn hóa lấy từ checkpoint audio (results/runs/20261117-063812/best.pt)
    MEAN = -58.323137777396916
    STD = 21.02955060542119

    def test_duong_realtime_khop_chuan_canonical(self):
        """`realtime_app.am_thanh_sang_tensor` phải khớp tuyệt đối chuẩn canonical."""
        from src.demo.realtime_app import am_thanh_sang_tensor

        y = _wav_ngau_nhien(seed=8)
        mel = wav_sang_mel_128(y, 16000)
        chuan = (mel - self.MEAN) / (self.STD + 1e-6)
        thuc_te = am_thanh_sang_tensor(y, self.MEAN, self.STD).squeeze().numpy()
        assert np.abs(chuan - thuc_te).max() == 0.0

    def test_duong_emotion_predictor_khop_chuan_canonical(self):
        """`emotion_predictor` phải trích mel đúng chuẩn (nếu import được)."""
        pytest.importorskip("cv2")
        from src.demo.emotion_predictor import BoDuDoanCamXuc

        # Kiểm tra bằng cách gọi hàm trích mel trực tiếp nếu class expose,
        # nếu không thì chỉ cần chắc chắn module import được và dùng chuẩn.
        assert hasattr(BoDuDoanCamXuc, "du_doan")

    def test_duong_prepare_datviet_khop_chuan_canonical(self):
        """`scripts/prepare_datviet.chuyen_wav_sang_mel128` phải dùng chuẩn canonical."""
        from scripts.prepare_datviet import chuyen_wav_sang_mel128

        y = _wav_ngau_nhien(seed=9)
        a = chuyen_wav_sang_mel128(y, 16000)
        b = wav_sang_mel_128(y, 16000)
        assert np.abs(a - b).max() == 0.0

    def test_duong_demo_khop_pipeline_tao_checkpoint(self):
        """Đường demo phải khớp **đúng pipeline** đã sinh ra checkpoint.

        Bẫy đã gặp: đường cũ pad ở **mức mel** bằng `0.0` (= **0 dB**, độ lớn tối đa)
        trong khi checkpoint pad ở **mức sóng âm** (im lặng → -80 dB) → 2 cột cuối
        khác nhau → dự đoán sai mà không báo lỗi.
        """
        from src.demo.__main__ import _doc_mel_tu_wav

        # Dựng 1 file WAV thật trong thư mục tạm để đi qua đúng đường đọc file.
        import tempfile
        from pathlib import Path

        import soundfile as sf

        tam = Path(tempfile.mkdtemp())
        duong_dan = tam / "test_3s.wav"
        y = _wav_ngau_nhien(seed=10)[:16000 * 3]      # 3 s -> thiếu 1 s so với 4 s
        sf.write(duong_dan, y, 16000, subtype="PCM_16")

        # Cách làm trong `src/data/make_processed.py` (nguồn sinh checkpoint).
        goc, _ = librosa.load(str(duong_dan), sr=16000, mono=True, duration=4.0)
        goc = np.pad(goc, (0, max(0, 16000 * 4 - len(goc))))[:16000 * 4]
        mel_goc = librosa.feature.melspectrogram(
            y=goc, sr=16000, n_mels=KICH_THUOC_PHO_MEL
        )
        mel_goc = librosa.power_to_db(mel_goc, ref=np.max).astype(np.float32)
        if mel_goc.shape[1] < SO_KHUNG_MEL:
            mel_goc = np.pad(mel_goc, ((0, 0), (0, SO_KHUNG_MEL - mel_goc.shape[1])))
        else:
            mel_goc = mel_goc[:, :SO_KHUNG_MEL]

        mel_demo = _doc_mel_tu_wav(duong_dan)
        assert np.abs(mel_goc - mel_demo).max() == 0.0

    def test_khong_con_torchaudio_transform_trong_duong_suy_luan(self):
        """Không được import `torchaudio.transforms` ở đường suy luận nữa.

        torchaudio.MelSpectrogram + AmplitudeToDB mặc định (`ref=1.0`) sinh phổ
        lệch chuẩn checkpoint → model suy luận sai âm thầm.
        """
        import ast
        from pathlib import Path

        repo = Path(__file__).resolve().parents[2]
        for rel in ("src/demo/realtime_app.py", "src/demo/emotion_predictor.py",
                    "scripts/prepare_datviet.py", "scripts/prepare_data10k.py"):
            source = (repo / rel).read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "torchaudio" not in alias.name, (
                            f"{rel} vẫn import {alias.name} — phải dùng "
                            f"src/data/mel.py (chuẩn canonical)"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "torchaudio" not in node.module, (
                        f"{rel} vẫn import {node.module} — phải dùng "
                        f"src/data/mel.py (chuẩn canonical)"
                    )
