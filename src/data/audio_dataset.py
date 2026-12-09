"""Dataset nhánh tiếng: WAV 16kHz mono -> Mel-spectrogram 128x128 (hoặc waveform thô)."""
import logging
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

TAN_SO_LAY_MAU = 16000
DO_DAI_GIAY = 4.0


class AudioDataset(Dataset):
    """Đọc file npy mel đã xử lý hoặc WAV gốc rồi trích mel on-the-fly.

    Output mỗi mẫu: ``{'mel': tensor [1,128,128], 'label': int}``.

    ``mode='waveform'`` trả waveform thô (chuẩn zero-mean unit-variance) — dùng
    cho biến thể Wav2Vec2 (không đi qua phổ Mel).
    """

    def __init__(self, csv_path: str | Path, transform=None, n_mels: int = 128, n_frames: int = 128,
                 mode: str = "mel", waveform_sec: float = 1.0,
                 num_classes: int | None = None):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.n_mels = n_mels
        self.n_frames = n_frames
        if mode not in ("mel", "waveform"):
            raise ValueError(f"mode phải là 'mel' hoặc 'waveform', nhận được: {mode}")
        self.mode = mode
        self.waveform_sec = waveform_sec
        # Chỉ cảnh báo 1 lần khi cache mel thiếu (D-24) — tránh spam log
        # với hàng chục nghìn mẫu.
        self._warned_missing_npy = False
        # Thang 7 lớp của project: bỏ mẫu thuộc lớp mở rộng
        # (contempt/boredom/excited = 7/8/9) — model chỉ có 7 đầu ra.
        if num_classes is not None and "label" in self.df.columns:
            n_truoc = len(self.df)
            self.df = self.df[self.df["label"] < num_classes].reset_index(drop=True)
            n_sau = len(self.df)
            if n_sau != n_truoc:
                logging.getLogger(__name__).info(
                    "[audio] lọc %d -> %d mẫu (bỏ lớp >= %d)",
                    n_truoc, n_sau, num_classes)

    def __len__(self) -> int:
        return len(self.df)

    def _doc_wav(self, path: str) -> np.ndarray:
        """Đọc WAV -> 16 kHz mono -> cắt/pad theo độ dài yêu cầu."""
        do_dai = DO_DAI_GIAY if self.mode == "mel" else self.waveform_sec
        target_len = int(TAN_SO_LAY_MAU * do_dai)
        try:
            import soundfile as sf
            y, sr = sf.read(str(path), dtype="float32", always_2d=True)
            y = y.mean(axis=1)          # stereo -> mono
            if sr != TAN_SO_LAY_MAU:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=TAN_SO_LAY_MAU)
        except ImportError:
            import librosa
            y, _ = librosa.load(str(path), sr=TAN_SO_LAY_MAU, mono=True, duration=do_dai)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]
        return y

    def _load_mel(self, path: str) -> np.ndarray:
        p = str(path)
        if p.endswith(".npy"):
            mel = self._load_mel_npy_or_fallback(p)
        else:
            # WAV gốc: trích mel bằng chuẩn canonical (`src/data/mel.py`, librosa)
            # — khớp checkpoint audio + web client (min -80 dB).
            # Sửa 2026-12-04 (D-19): trước đây gọi librosa trực tiếp với
            # `n_fft` mặc định (2048) và `power_to_db(ref=max)` — trùng chuẩn,
            # nhưng dùng chung hàm để không bao giờ lệch trong tương lai.
            from .mel import wav_sang_mel_128
            y = self._doc_wav(p)
            mel = wav_sang_mel_128(y, TAN_SO_LAY_MAU)
        # Chuẩn hóa kích thước về [n_mels, n_frames]
        if mel.shape[1] < self.n_frames:
            mel = np.pad(mel, ((0, 0), (0, self.n_frames - mel.shape[1])))
        else:
            mel = mel[:, : self.n_frames]
        # Chuẩn hóa mean/std đơn giản
        mean, std = float(mel.mean()), float(mel.std()) + 1e-6
        mel = (mel - mean) / std
        return mel.astype(np.float32)

    def _load_mel_npy_or_fallback(self, npy_path: str) -> np.ndarray:
        """Nạp mel từ cache `.npy`; nếu file hỏng/mất -> trích lại từ WAV gốc.

        Sửa 2026-12-08 (D-24): cache mel có thể bị thiếu một phần (Colab bị
        ngắt giữa lúc build cache, hoặc session bị xoá `data/processed`).
        Trước đây `np.load` ném `FileNotFoundError` -> **làm hỏng cả run train**.
        Nay fallback sang WAV gốc (chậm hơn ~60 lần ở phần data nhưng vẫn chạy
        được) và chỉ cảnh báo 1 lần cho cả dataset.
        """
        try:
            return np.load(npy_path).astype(np.float32)
        except (FileNotFoundError, OSError, ValueError, EOFError) as exc:
            if not self._warned_missing_npy:
                self._warned_missing_npy = True
                logging.getLogger(__name__).warning(
                    "[audio] cache mel thiếu/hỏng (%s: %s) -> trích lại từ WAV "
                    "gốc (chậm hơn). Hãy chạy lại `python -m src.data.build_mel_cache` "
                    "để tạo lại cache cho lần train sau.",
                    type(exc).__name__, exc)
            return self._mel_from_wav_fallback(npy_path)

    def _mel_from_wav_fallback(self, npy_path: str) -> np.ndarray:
        """Trích lại mel từ WAV gốc khi cache `.npy` không dùng được.

        Nguồn WAV lấy theo thứ tự ưu tiên:
          1. Cột `filepath` trong manifest (nhanh + chính xác nhất).
          2. `rglob` trong `data/processed` — chỉ khi (1) không có.
        """
        from .mel import wav_sang_mel_128

        stem = Path(npy_path).stem
        wav = None

        # (1) manifest có cột `filepath` -> dùng luôn
        if "filepath" in self.df.columns:
            for raw in self.df["filepath"].tolist():
                if Path(str(raw)).stem == stem:
                    cand = Path(self._resolve_path(str(raw)))
                    if cand.exists():
                        wav = cand
                        break

        # (2) fallback: quét cây `data/processed`
        if wav is None:
            root = Path("data/processed")
            if root.exists():
                for p in root.rglob(f"{stem}.wav"):
                    wav = p
                    break

        if wav is None:
            raise FileNotFoundError(
                f"Không tìm thấy WAV gốc cho '{stem}.npy' (đã thử cột "
                f"'filepath' trong manifest và rglob trong "
                f"{Path('data/processed').resolve()}). Cache mel bị thiếu và "
                f"không có WAV để trích lại.")

        y = self._doc_wav(self._resolve_path(str(wav)))
        return wav_sang_mel_128(y, TAN_SO_LAY_MAU)

    def _load_waveform(self, path: str) -> np.ndarray:
        """Waveform thô, chuẩn hóa zero-mean unit-variance (yêu cầu Wav2Vec2)."""
        y = self._doc_wav(path).astype(np.float32)
        y = y - float(y.mean())
        std = float(y.std()) + 1e-6
        return (y / std).astype(np.float32)

    def _resolve_path(self, raw: str) -> str:
        """Chuẩn hóa đường dẫn để chạy được trên mọi OS (Windows / Linux / Colab).

        Manifest có thể chứa đường dẫn tuyệt đối (sinh trên Windows) nhưng chạy
        trên Linux/Colab -> thử lại theo đường dẫn tương đối.
        """
        p = Path(str(raw))
        if p.exists():
            return str(p)
        posix = str(raw).replace("\\", "/")
        for marker in ("/data/", "data/"):
            idx = posix.rfind(marker)
            if idx >= 0:
                cand = Path(posix[idx + 1:])
                if cand.exists():
                    return str(cand)
        try:
            cand = Path.cwd() / p.name
            if cand.exists():
                return str(cand)
        except Exception:
            pass
        return str(p)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        key = "mel_path" if "mel_path" in self.df.columns else ("filepath" if "filepath" in self.df.columns else "path")
        label_col = "label" if "label" in self.df.columns else "emotion"
        label = int(row[label_col])

        if self.mode == "waveform":
            wav_t = torch.from_numpy(self._load_waveform(self._resolve_path(row[key])))
            if self.transform is not None:
                wav_t = self.transform(wav_t)
            return {"waveform": wav_t, "label": torch.tensor(label, dtype=torch.long)}

        mel = self._load_mel(self._resolve_path(row[key]))
        mel_t = torch.from_numpy(mel).unsqueeze(0)
        if self.transform is not None:
            mel_t = self.transform(mel_t)
        return {"mel": mel_t, "label": torch.tensor(label, dtype=torch.long)}
