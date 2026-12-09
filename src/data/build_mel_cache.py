"""Cache mel-spectrogram dạng `.npy` cho nhánh tiếng (tăng tốc train).

Hiện trạng: mỗi epoch đọc WAV + tính lại mel bằng librosa → ~624 ms/mẫu
(12 giờ cho 70k mẫu). Nút thắt nằm ở I/O + DSP chứ không phải ở model.

Cách này tính mel **1 lần** rồi lưu `.npy` (float32, shape [128, 128]):
  - lần đầu: ~12 giờ/70k mẫu (chia nhiều tiến trình → ~1-1,5 giờ)
  - mỗi epoch sau: đọc `.npy` ~1 ms → nhanh gấp ~600 lần ở phần data

Split manifest được ghi lại với cột `mel_path` để `AudioDataset` tự dùng cache.

CLI:
    python -m src.data.build_mel_cache --train-csv ... --val-csv ... --test-csv ...
    python -m src.data.build_mel_cache --workers 8
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DURATION_SEC = 4.0
N_MELS = 128
# Chuẩn mel canonical (src/data/mel.py): n_fft=2048, hop=512, ref=max, top_db=80.
# ⚠️ Không dùng n_fft=1024 — sẽ lệch với checkpoint đã train (D-19).
N_FFT = 2048
HOP_LENGTH = 512


def mel_path_for(wav_path: str, cache_root: str | Path) -> str:
    """Đường dẫn file .npy cache tương ứng với file WAV.

    Luôn trả về đường dẫn **tương đối** theo POSIX để manifest chạy được
    trên mọi OS (Windows / Linux / Colab). Nếu dùng đường dẫn tuyệt đối,
    manifest sinh trên Windows sẽ hỏng khi chạy trên Colab (Linux).
    """
    p = Path(wav_path)
    # gom theo thư mục cha (train/val/test) để tránh trùng tên
    out = Path(cache_root) / p.parent.name / f"{p.stem}.npy"
    return out.as_posix()


def _compute_one(args) -> tuple[str, bool, str]:
    """Tính mel 1 file. Chạy trong worker process.

    Dùng đúng công thức của ``src.data.mel.wav_sang_mel_128`` (librosa
    ``n_fft=2048, hop_length=512``, ``power_to_db(ref=max, top_db=80)``)
    để cache khớp 100% với lúc train không cache.
    """
    wav_path, out_path = args
    out = Path(out_path)
    if out.exists():
        return wav_path, True, "cached"
    try:
        import librosa
        import soundfile as sf
        y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
        target = int(SAMPLE_RATE * DURATION_SEC)
        if len(y) < target:
            y = np.pad(y, (0, target - len(y)))
        else:
            y = y[:target]
        mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE,
                                            n_mels=N_MELS, n_fft=N_FFT,
                                            hop_length=HOP_LENGTH)
        mel = librosa.power_to_db(mel, ref=np.max, top_db=80).astype(np.float32)
        # chuan hoa kich thuoc ve [n_mels, 128]
        if mel.shape[1] < 128:
            mel = np.pad(mel, ((0, 0), (0, 128 - mel.shape[1])))
        else:
            mel = mel[:, :128]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        # np.save tu them ".npy" vao ten -> dung file handle de ghi dung ten
        with open(tmp, "wb") as fh:
            np.save(fh, mel)
        tmp.replace(out)
        return wav_path, True, "ok"
    except Exception as exc:  # noqa: BLE001
        return wav_path, False, f"{type(exc).__name__}: {exc}"


def _resolve_wav_path(raw: str) -> str:
    """Chuẩn hóa đường dẫn WAV để chạy được trên mọi OS (Windows / Linux / Colab).

    Manifest có thể chứa đường dẫn tuyệt đối sinh trên Windows
    (``E:/DAKHDL/data/processed/...``) nhưng chạy trên Colab (Linux) sẽ
    không tồn tại -> thử lại theo đường dẫn tương đối.

    Logic giống hệt ``src/data/audio_dataset.py::AudioDataset._resolve_path``.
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


def build_cache(csv_paths: list[str], cache_root: str | Path,
                workers: int = 8, limit: int | None = None) -> pd.DataFrame:
    """Tinh mel cho tat ca file trong cac manifest, tra ve DataFrame moi."""
    cache_root = Path(cache_root)
    frames = []
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        df["mel_path"] = df["filepath"].map(
            lambda p: mel_path_for(p, cache_root))
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    jobs = []
    seen = set()
    for _, row in all_df.iterrows():
        wav = _resolve_wav_path(row["filepath"])
        if wav in seen:
            continue
        seen.add(wav)
        jobs.append((wav, row["mel_path"]))

    if limit:
        jobs = jobs[:limit]

    n_cached = sum(1 for _, o in jobs if Path(o).exists())
    logger.info(f"{len(jobs)} file (da cache {n_cached}, can tinh "
                f"{len(jobs) - n_cached})")

    if n_cached < len(jobs):
        t0 = time.time()
        done = 0
        errors = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_compute_one, j): j for j in jobs
                    if not Path(j[1]).exists()}
            for fut in as_completed(futs):
                wav, ok, msg = fut.result()
                done += 1
                if not ok:
                    errors.append((wav, msg))
                if done % 200 == 0 or done == len(futs):
                    el = time.time() - t0
                    rate = done / max(el, 1e-6)
                    eta = (len(futs) - done) / max(rate, 1e-6)
                    logger.info(f"  {done}/{len(futs)} ({rate:.1f}/s) "
                                f"ETA {eta/60:.1f} phut")
        if errors:
            logger.warning(f"{len(errors)} file loi, vd: {errors[:3]}")
            logger.warning(
                "  → Các file này sẽ được AudioDataset trích lại từ WAV gốc "
                "(train vẫn chạy được nhưng chậm hơn). Chạy lại lệnh này "
                "sau khi hết lỗi để tạo lại cache.")

    # ghi manifest moi voi cot mel_path
    # D-24: ghi kem cot `mel_ok` (True/False) cho biet file .npy co that su
    # ton tai hay khong. Truoc day manifest duoc ghi du chua tinh xong cache ->
    # `np.load` nem FileNotFoundError lam hong ca run train.
    out_frames = []
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        df["mel_path"] = df["filepath"].map(
            lambda p: mel_path_for(p, cache_root))
        df["mel_ok"] = df["mel_path"].map(lambda p: Path(p).exists())
        n_ok = int(df["mel_ok"].sum())
        n_bad = len(df) - n_ok
        out = Path(csv_path).with_name(
            Path(csv_path).stem + "_mel" + Path(csv_path).suffix)
        df.to_csv(out, index=False)
        logger.info(f"manifest -> {out}")
        if n_bad:
            logger.warning(
                "  ⚠️  %d/%d file .npy CHƯA có (thiếu %d) -> AudioDataset "
                "sẽ tự trích lại từ WAV gốc (chậm hơn ~60 lần ở phần data). "
                "Chạy lại lệnh này để tạo lại phần cache còn thiếu.",
                n_bad, len(df), n_bad)
        else:
            logger.info(f"  ✅ cache mel đầy đủ ({n_ok}/{len(df)})")
        out_frames.append(out)
    return all_df


def main():
    p = argparse.ArgumentParser(
        description="Cache mel-spectrogram .npy cho nhanh tieng")
    p.add_argument("--train-csv", default="data/splits/audio_wav_hq_train.csv")
    p.add_argument("--val-csv", default="data/splits/audio_wav_hq_val.csv")
    p.add_argument("--test-csv", default="data/splits/audio_wav_hq_test.csv")
    p.add_argument("--cache-root", default="data/processed/audio_mel_cache")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--limit", type=int, default=None,
                   help="Gioi han so file (de test)")
    args = p.parse_args()

    csvs = [c for c in (args.train_csv, args.val_csv, args.test_csv)
            if Path(c).exists()]
    if not csvs:
        raise SystemExit("Khong tim thay manifest nao")
    logger.info(f"cache mel -> {args.cache_root} ({len(csvs)} manifest, "
                f"{args.workers} workers)")
    build_cache(csvs, args.cache_root, args.workers, args.limit)
    logger.info("HOAN TAT")


if __name__ == "__main__":
    main()
