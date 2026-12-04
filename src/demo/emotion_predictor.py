"""Module suy luận gọn nhẹ để tích hợp vào giao diện (Web/FastAPI, PyQt, Tkinter, Streamlit...).

Cách dùng cho bạn làm giao diện:
    from src.demo.emotion_predictor import BoDuDoanCamXuc

    bo_du_doan = BoDuDoanCamXuc(
        face_ckpt="results/runs/20261202_055803/best.pt",
        audio_ckpt="results/runs/20261117_063812/best.pt",
        phuong_phap="geometric",   # hoặc "arithmetic"
        trong_so_mat=0.5,
    )
    ket_qua = bo_du_doan.du_doan(anh_bgr=frame_tu_cam, song_am_16k=audio_float32)
    print(ket_qua["nhan_vi"], ket_qua["do_tu_tin"], ket_qua["xac_suat"])
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
# Sửa 2026-12-04 (D-19): bỏ `torchaudio` — mel dùng chuẩn canonical `src/data/mel.py`.

from ..data.labels import CHI_SO_MAT_7_SANG_4, lay_ten_lop, lay_ten_lop_vi
from ..models.architectures import AudioCNN, FaceCNN

# Gốc repo (để tìm file cascade Haar)
THU_MUC_GOC = Path(__file__).resolve().parents[2]


class BoDuDoanCamXuc:
    """Bộ suy luận đa phương thức (Khuôn mặt + Giọng nói) tách biệt hoàn toàn khỏi giao diện OpenCV."""

    def __init__(
        self,
        face_ckpt: str | None = None,
        audio_ckpt: str | None = None,
        phuong_phap: str = "geometric",
        trong_so_mat: float = 0.5,
        thiet_bi: str | None = None,
    ):
        self.device = thiet_bi or ("cuda" if torch.cuda.is_available() else "cpu")
        self.phuong_phap = phuong_phap
        self.trong_so_mat = float(trong_so_mat)

        self.face_model, self.face_mean, self.face_std, self.n_face = self._nap_nhanh(face_ckpt, "face")
        self.audio_model, self.audio_mean, self.audio_std, self.n_audio = self._nap_nhanh(audio_ckpt, "audio")

        self.num_classes = (
            self.n_audio if (self.audio_model and self.n_audio == 4)
            else (self.n_face if self.face_model else (self.n_audio if self.audio_model else 7))
        )
        self.nhan_en = lay_ten_lop(self.num_classes)
        self.nhan_vi = lay_ten_lop_vi(self.num_classes)

        # Sửa 2026-12-04 (D-19): chuẩn Mel-spectrogram canonical của project —
        # librosa, `n_fft=2048`, `hop=512`, `power_to_db(ref=max, top_db=80)` → giá trị
        # trong [-80, 0] dB, khớp **tuyệt đối** checkpoint audio + web client.
        # Trước đây dùng torchaudio (`n_fft=1024`, `AmplitudeToDB` mặc định `ref=1.0`)
        # → lệch trung bình 18,7 dB, cực đại 66 dB so với checkpoint → accuracy realtime suy giảm.
        self.mel_tf = None  # giữ tương thích thuộc tính cũ, không dùng nữa

        # `opencv-python >= 5.0` đã bỏ `cv2.CascadeClassifier` — dùng FaceDetectorYN (YuNet) nếu có.
        self.face_cascade = None
        self.face_detector_yunet = None
        if hasattr(cv2, "FaceDetectorYN"):
            try:
                detector = cv2.FaceDetectorYN_create()
                duong_dan_yunet = (THU_MUC_GOC / "web" / "public" / "models"
                                   / "face_detection_yunet_2023mar.onnx")
                if duong_dan_yunet.is_file():
                    detector.setModel(str(duong_dan_yunet))
                    self.face_detector_yunet = detector
            except Exception:  # noqa: BLE001 - thiếu model -> fallback Haar
                self.face_detector_yunet = None
        if self.face_detector_yunet is None and hasattr(cv2, "CascadeClassifier"):
            haar_path = THU_MUC_GOC / "haarcascade_frontalface_default.xml"
            if not haar_path.exists() and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.face_cascade = cv2.CascadeClassifier(str(haar_path))

    def _nap_nhanh(self, ckpt_path: str | None, nhanh: str):
        if not ckpt_path or not os.path.exists(ckpt_path):
            return None, (0.5 if nhanh == "face" else 0.0), (0.5 if nhanh == "face" else 1.0), 7
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        so_lop = int(ck.get("num_classes", 7))
        mean = float(ck.get("mean", 0.5 if nhanh == "face" else 0.0))
        std = float(ck.get("std", 0.5 if nhanh == "face" else 1.0))
        m_cfg = ck.get("cfg", {}).get("model", {})
        if nhanh == "face":
            model = FaceCNN(
                num_classes=so_lop,
                pretrained=False,
                remove_maxpool=bool(m_cfg.get("remove_maxpool", False)),
                input_size=int(m_cfg.get("input_size", 48)),
                dropout=float(m_cfg.get("dropout", 0.0)),
            )
        else:
            model = AudioCNN(num_classes=so_lop, dropout=float(m_cfg.get("dropout", 0.3)))
        model.load_state_dict(ck["model"] if "model" in ck else ck)
        model.to(self.device).eval()
        return model, mean, std, so_lop

    def _cat_khuon_mat(self, anh_bgr: np.ndarray):
        anh_xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr
        khung = None
        ds = None
        if self.face_detector_yunet is not None:
            try:
                _, ky = self.face_detector_yunet.detect(anh_xam)
                if ky is not None and len(ky) > 0:
                    ds = [tuple(int(v) for v in ky[0][:4])]
            except Exception:  # noqa: BLE001 - lỗi detector -> thử backend còn lại
                ds = None
        if not ds and self.face_cascade is not None and not self.face_cascade.empty():
            ds = self.face_cascade.detectMultiScale(anh_xam, 1.2, 4, minSize=(40, 40))
        if ds is not None and len(ds) > 0:
            x, y, w, h = [int(v) for v in max(ds, key=lambda b: b[2] * b[3])]
            le = int(0.1 * max(w, h))
            H, W = anh_xam.shape
            cat = anh_xam[max(0, y - le):min(H, y + h + le), max(0, x - le):min(W, x + w + le)]
            khung = (x, y, w, h)
            anh_xam = cat if cat.size > 0 else anh_xam
        anh_48 = cv2.equalizeHist(cv2.resize(anh_xam, (48, 48), interpolation=cv2.INTER_AREA))
        arr = (anh_48.astype(np.float32) / 255.0 - self.face_mean) / (self.face_std + 1e-6)
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self.device), khung

    @torch.no_grad()
    def du_doan(self, anh_bgr: np.ndarray | None = None, song_am_16k: np.ndarray | None = None) -> dict:
        """Nhận ảnh BGR/xám và/hoặc mảng sóng âm float32 (16 kHz) -> trả về từ điển kết quả."""
        p_f, p_a, khung_mat = None, None, None

        if anh_bgr is not None and self.face_model is not None:
            f_in, khung_mat = self._cat_khuon_mat(anh_bgr)
            p_f = F.softmax(self.face_model(f_in), dim=-1).cpu().numpy()[0]
            if self.num_classes == 4 and len(p_f) == 7:
                p_f = p_f[CHI_SO_MAT_7_SANG_4]
                p_f = p_f / (p_f.sum() + 1e-9)

        if song_am_16k is not None and len(song_am_16k) > 0 and self.audio_model is not None:
            from ..data.mel import wav_sang_mel_128
            mel = wav_sang_mel_128(np.asarray(song_am_16k, dtype=np.float32), 16000)
            mel = (mel - self.audio_mean) / (self.audio_std + 1e-6)
            p_a = F.softmax(self.audio_model(mel.unsqueeze(0).to(self.device)), dim=-1).cpu().numpy()[0]

        if p_f is None and p_a is None:
            return {"co_ket_qua": False, "nhan_en": None, "nhan_vi": None, "do_tu_tin": 0.0}

        if p_f is not None and p_a is not None:
            w = self.trong_so_mat
            if self.phuong_phap == "geometric":
                lp = w * np.log(np.clip(p_f, 1e-9, 1.0)) + (1.0 - w) * np.log(np.clip(p_a, 1e-9, 1.0))
                lp -= lp.max()
                p_final = np.exp(lp)
                p_final = p_final / p_final.sum()
            else:
                p_final = w * p_f + (1.0 - w) * p_a
        else:
            p_final = p_f if p_f is not None else p_a

        idx = int(np.argmax(p_final))
        return {
            "co_ket_qua": True,
            "nhan_en": self.nhan_en[idx],
            "nhan_vi": self.nhan_vi[idx],
            "do_tu_tin": float(p_final[idx]),
            "xac_suat": {k: float(v) for k, v in zip(self.nhan_vi, p_final)},
            "xac_suat_mat": ({k: float(v) for k, v in zip(self.nhan_vi, p_f)} if p_f is not None else None),
            "xac_suat_tieng": ({k: float(v) for k, v in zip(self.nhan_vi, p_a)} if p_a is not None else None),
            "khung_mat": khung_mat,
        }
