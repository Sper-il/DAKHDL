"""CLI demo 1 lệnh — `python -m src.demo`.

Đặc tả: `docs/demo.md`, `docs/plan_remaining.md` bước 4.2.

```bash
python -m src.demo \
  --image data/processed/demo/face_01.png \
  --audio data/processed/demo/voice_01.wav \
  --face-ckpt models/checkpoints/face/best.pt \
  --audio-ckpt models/checkpoints/audio/best.pt \
  --w-face 0.5 --w-audio 0.5
```

Nguyên tắc:
  - `num_classes` suy từ shape checkpoint — KHÔNG hardcode 7/10.
  - Nhãn lấy từ `EMOTIONS` trong `src/models/fusion.py` (thứ tự khớp cả 2 nhánh).
  - Tiền xử lý: ảnh -> 48×48 grayscale, normalize theo mean/std của checkpoint;
    audio -> 16 kHz mono, pad/cắt 4 giây, Mel 128×128.
  - Logic fusion dùng lại `fuse_probs` từ `src/models/fusion.py` (nguồn sự thật duy nhất).
  - Output: `results/demo/<ts>/result.json` + `index.html` (mở offline).

Cờ `--no-face` / `--no-audio` cho phép chạy khi chỉ có 1 modality.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ..data.labels import EMOTIONS, EMOTIONS_VI
from ..evaluation.data import build_branch_model, infer_num_classes, load_ckpt
from ..evaluation.visualize_html import build_demo_page
from ..models.fusion import fuse_probs
from ..training.trainer_legacy import pick_device

REPO_ROOT = Path(__file__).resolve().parents[2]

# Kích thước đầu vào — khớp với kiến trúc FaceCNN / AudioCNN
KICH_THUOC_ANH_MAT = 48
KICH_THUOC_PHO_MEL = 128
THOI_LUONG_AUDIO = 4.0
TAN_SO_LAY_MAU = 16000


def log(msg: str) -> None:
    print(f"[demo] {msg}", flush=True)


# ----------------------------------------------------------------- tiền xử lý ảnh
def _doc_anh_mat(duong_dan: Path) -> np.ndarray:
    """Đọc ảnh -> grayscale, resize về 48×48, chuẩn hóa [0,1] -> float32 [48,48]."""
    from PIL import Image

    with Image.open(duong_dan) as im:
        im = im.convert("L").resize((KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT),
                                    Image.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr


def _doc_mel_tu_wav(duong_dan: Path) -> np.ndarray:
    """Đọc WAV -> 16 kHz mono, cắt/pad 4 giây -> Mel 128×128 (dB) -> float32.

    Nếu file là `.npy` (phổ Mel đã xử lý sẵn) thì nạp thẳng.

    ⚠️ Sửa 2026-12-04 (D-19): dùng chuẩn mel canonical `src/data/mel.py`
    (librosa, `n_fft=2048`, `power_to_db(ref=max, top_db=80)`) — khớp **tuyệt đối**
    checkpoint audio + web client. Trước đây gọi librosa trực tiếp với tham số
    rời rạc, dễ lệch khỏi chuẩn khi ai đó sửa.
    """
    duong_dan = Path(duong_dan)
    if duong_dan.suffix.lower() == ".npy":
        mel = np.load(duong_dan).astype(np.float32)
        return _chuan_hoa_kich_thuoc_mel(mel)

    import librosa

    y, _ = librosa.load(str(duong_dan), sr=TAN_SO_LAY_MAU, mono=True,
                         duration=THOI_LUONG_AUDIO)
    if y is None or len(y) == 0:
        raise ValueError(f"Không đọc được âm thanh từ {duong_dan}")

    from ..data.mel import wav_sang_mel_128
    mel = wav_sang_mel_128(y, TAN_SO_LAY_MAU, do_dai_giay=THOI_LUONG_AUDIO)
    return _chuan_hoa_kich_thuoc_mel(mel)


def _chuan_hoa_kich_thuoc_mel(mel: np.ndarray) -> np.ndarray:
    """Cắt/pad phổ Mel về đúng 128×128."""
    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim != 2:
        raise ValueError(f"Phổ Mel phải là mảng 2D, nhận shape {mel.shape}")
    if mel.shape[0] != KICH_THUOC_PHO_MEL:
        # chuyển về đúng số hàng Mel bằng cách nội suy theo trục tần số
        hang_cu = mel.shape[0]
        vi_tri_cu = np.linspace(0, hang_cu - 1, KICH_THUOC_PHO_MEL)
        mel = np.stack([np.interp(vi_tri_cu, np.arange(hang_cu), mel[h])
                        for h in range(mel.shape[1])], axis=1).astype(np.float32)
    if mel.shape[1] < KICH_THUOC_PHO_MEL:
        mel = np.pad(mel, ((0, 0), (0, KICH_THUOC_PHO_MEL - mel.shape[1])))
    return mel[:, :KICH_THUOC_PHO_MEL]


# ----------------------------------------------------------------- suy luận
@torch.no_grad()
def _suy_luan_face(model, anh: np.ndarray, mean: float, std: float, device) -> np.ndarray:
    """Ảnh [48,48] -> xác suất lớp (numpy, shape [C])."""
    x = torch.from_numpy(anh).float().unsqueeze(0).unsqueeze(0)
    x = (x - float(mean)) / float(std)
    x = x.to(device)
    logits = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()[0]


@torch.no_grad()
def _suy_luan_audio(model, mel: np.ndarray, mean: float, std: float, device) -> np.ndarray:
    """Phổ Mel [128,128] -> xác suất lớp (numpy, shape [C])."""
    x = torch.from_numpy(mel).float().unsqueeze(0).unsqueeze(0)
    x = (x - float(mean)) / float(std)
    x = x.to(device)
    logits = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()[0]


# ----------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.demo", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="đường dẫn ảnh khuôn mặt (48×48 grayscale)")
    ap.add_argument("--audio", help="đường dẫn file âm thanh (.wav hoặc .npy mel)")
    ap.add_argument("--face-ckpt", help="checkpoint nhánh mặt (best.pt)")
    ap.add_argument("--audio-ckpt", help="checkpoint nhánh tiếng (best.pt)")
    ap.add_argument("--w-face", type=float, default=0.5,
                    help="trọng số nhánh mặt khi fusion (mặc định 0.5)")
    ap.add_argument("--w-audio", type=float, default=None,
                    help="trọng số nhánh tiếng (mặc định = 1 - w_face)")
    ap.add_argument("--method", default="geometric",
                    choices=["arithmetic", "geometric"], help="cơ chế fusion")
    ap.add_argument("--out-dir", help="thư mục ghi kết quả (mặc định results/demo/<ts>)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    ap.add_argument("--no-face", action="store_true",
                    help="bỏ nhánh mặt (chạy chỉ với tiếng)")
    ap.add_argument("--no-audio", action="store_true",
                    help="bỏ nhánh tiếng (chạy chỉ với mặt)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    use_face = not args.no_face
    use_audio = not args.no_audio
    if use_face and not args.image:
        log("Cần --image (hoặc dùng --no-face để bỏ nhánh mặt).")
        return 2
    if use_audio and not args.audio:
        log("Cần --audio (hoặc dùng --no-audio để bỏ nhánh tiếng).")
        return 2
    if use_face and not args.face_ckpt:
        log("Cần --face-ckpt để chạy nhánh mặt.")
        return 2
    if use_audio and not args.audio_ckpt:
        log("Cần --audio-ckpt để chạy nhánh tiếng.")
        return 2

    device = pick_device(args.device)
    log(f"Thiết bị: {device}")

    # ---------------------------------------------------------- load checkpoint
    face_ck = load_ckpt(args.face_ckpt, "cpu") if (use_face and args.face_ckpt) else None
    audio_ck = load_ckpt(args.audio_ckpt, "cpu") if (use_audio and args.audio_ckpt) else None

    face_n = infer_num_classes(face_ck) if face_ck else None
    audio_n = infer_num_classes(audio_ck) if audio_ck else None
    if face_ck and audio_ck and face_n != audio_n:
        raise SystemExit(f"Số lớp khác nhau: mặt {face_n}, tiếng {audio_n}. "
                         "Hai nhánh phải dùng chung thang nhãn.")
    num_classes = face_n or audio_n
    if num_classes is None:
        log("Không suy được số lớp từ checkpoint.")
        return 2

    nhan_en = EMOTIONS[:num_classes]
    nhan_vi = EMOTIONS_VI[:num_classes]
    log(f"Số lớp: {num_classes} — {nhan_en}")

    # ---------------------------------------------------------- chuẩn bị input
    anh = None
    if use_face:
        duong_dan = Path(args.image)
        if not duong_dan.is_file():
            log(f"Không tìm thấy ảnh: {duong_dan}")
            return 2
        anh = _doc_anh_mat(duong_dan)

    mel = None
    if use_audio:
        duong_dan = Path(args.audio)
        if not duong_dan.is_file():
            log(f"Không tìm thấy âm thanh: {duong_dan}")
            return 2
        mel = _doc_mel_tu_wav(duong_dan)

    # ---------------------------------------------------------- suy luận
    probs_face = None
    probs_audio = None

    if face_ck:
        model, _ = build_branch_model("face", face_ck)
        model.to(device).eval()
        mean = float(face_ck.get("mean", 0.5))
        std = float(face_ck.get("std", 0.5))
        t0 = time.perf_counter()
        probs_face = _suy_luan_face(model, anh, mean, std, device)
        log(f"Nhánh mặt: {time.perf_counter() - t0:.3f} s | mean={mean:.4f} std={std:.4f}")

    if audio_ck:
        model, _ = build_branch_model("audio", audio_ck)
        model.to(device).eval()
        mean = float(audio_ck.get("mean", 0.0))
        std = float(audio_ck.get("std", 1.0))
        t0 = time.perf_counter()
        probs_audio = _suy_luan_audio(model, mel, mean, std, device)
        log(f"Nhánh tiếng: {time.perf_counter() - t0:.3f} s | mean={mean:.4f} std={std:.4f}")

    # ---------------------------------------------------------- fusion
    w_face = float(args.w_face)
    w_audio = float(args.w_audio) if args.w_audio is not None else 1.0 - w_face
    if w_face + w_audio <= 0:
        log("w_face + w_audio phải > 0.")
        return 2

    t0 = time.perf_counter()
    if probs_face is not None and probs_audio is not None:
        probs = fuse_probs(probs_face, probs_audio, w_face, w_audio, args.method)
        nhanh = "fusion (mặt + tiếng)"
    elif probs_face is not None:
        probs = probs_face
        w_face, w_audio = 1.0, 0.0
        nhanh = "chỉ nhánh mặt"
    else:
        probs = probs_audio
        w_face, w_audio = 0.0, 1.0
        nhanh = "chỉ nhánh tiếng"
    thoi_gian_ms = (time.perf_counter() - t0) * 1000.0

    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    probs = probs / max(float(probs.sum()), 1e-12)
    chi_so = int(np.argmax(probs))
    cam_xuc = nhan_en[chi_so] if chi_so < len(nhan_en) else str(chi_so)
    do_tin_cay = float(probs[chi_so])

    # ---------------------------------------------------------- ghi kết quả
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("results") / "demo" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    ket_qua = {
        "emotion": cam_xuc,
        "emotion_vi": nhan_vi[chi_so] if chi_so < len(nhan_vi) else "",
        "confidence": do_tin_cay,
        "probs_fused": [float(p) for p in probs],
        "inference_time_ms": thoi_gian_ms,
        "num_classes": num_classes,
        "class_names": nhan_en,
        "class_names_vi": nhan_vi,
        "mode": nhanh,
        "method": args.method,
        "w_face": w_face,
        "w_audio": w_audio,
        "probs_face": None if probs_face is None else [float(p) for p in probs_face],
        "probs_audio": None if probs_audio is None else [float(p) for p in probs_audio],
        "image": str(args.image) if args.image else None,
        "audio": str(args.audio) if args.audio else None,
        "face_ckpt": str(args.face_ckpt) if args.face_ckpt else None,
        "audio_ckpt": str(args.audio_ckpt) if args.audio_ckpt else None,
        "device": str(device),
        "timestamp": ts,
    }

    duong_dan_json = out_dir / "result.json"
    with open(duong_dan_json, "w", encoding="utf-8") as f:
        json.dump(ket_qua, f, indent=2, ensure_ascii=False)

    duong_dan_html = build_demo_page(ket_qua, out_dir / "index.html",
                                    image_path=args.image if args.image else None,
                                    title="Demo — Emotion Fusion")

    log("=" * 60)
    log(f"Cảm xúc dự đoán : {cam_xuc} ({ket_qua['emotion_vi']})")
    log(f"Độ tin cậy       : {do_tin_cay:.4f}")
    log(f"Chế độ           : {nhanh} | method={args.method} "
        f"w_face={w_face:.2f} w_audio={w_audio:.2f}")
    log(f"Thời gian suy luận: {thoi_gian_ms:.2f} ms")
    log(f"Đã ghi           : {duong_dan_json}")
    log(f"Đã ghi           : {duong_dan_html}")
    log("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
