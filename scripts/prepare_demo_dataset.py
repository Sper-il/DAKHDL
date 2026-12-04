#!/usr/bin/env python3
"""
Trích xuất bộ mẫu kiểm thử chuẩn cho 7 lớp cảm xúc cơ bản SAU KHI ĐÁNH GIÁ TEST ĐÃ HOÀN TẤT:
  - 7 ảnh khuôn mặt thực tế từ `data/processed/face_10k/test/`
  - 7 tệp giọng nói WAV 16 kHz thực tế từ `data/processed/audio_wav_10k/val/`

Lưu gọn vào `web/public/demo_samples/` kèm `manifest.json` để giao diện Web test 1-click trên mọi thiết bị.

Thang cảm xúc chuẩn: 7 lớp (angry, disgust, fear, happy, sad, surprise, neutral).
Xem `docs/decisions.md` D-13 (2026-12-04) — 3 lớp mở rộng đã bị loại khỏi thiết kế.

Cách dùng:
    python scripts/prepare_demo_dataset.py
    python scripts/prepare_demo_dataset.py --face-run results/runs/20261202-055803 \
                                         --audio-run results/runs/20261117-063812
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "web" / "public" / "demo_samples"
FACE_OUT = OUT_DIR / "faces"
AUDIO_OUT = OUT_DIR / "audio"

FACE_DIR = ROOT / "data" / "processed" / "face_10k" / "test"
AUDIO_DIR = ROOT / "data" / "processed" / "audio_wav_10k" / "val"
RUNS_DIR = ROOT / "results" / "runs"

# Thang cảm xúc chuẩn — 7 lớp cơ bản
EMOTIONS = [
    ("angry", "Giận dữ"),
    ("disgust", "Ghê tởm"),
    ("fear", "Sợ hãi"),
    ("happy", "Vui vẻ"),
    ("sad", "Buồn"),
    ("surprise", "Ngạc nhiên"),
    ("neutral", "Trung tính"),
]


def write_grayscale_png(path: Path, width: int, height: int, pixels: list[int]):
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)
        row_start = y * width
        raw_rows.extend(pixels[row_start: row_start + width])

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    png = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr)
           + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b""))
    path.write_bytes(png)


def bilinear_upscale_u8(pixels48: list[int], src_size: int = 48, dst_size: int = 192) -> list[int]:
    out = [0] * (dst_size * dst_size)
    scale = src_size / dst_size
    for y in range(dst_size):
        sy = (y + 0.5) * scale - 0.5
        y0 = max(0, int(sy // 1))
        y1 = min(src_size - 1, y0 + 1)
        wy = max(0.0, min(1.0, sy - y0))
        for x in range(dst_size):
            sx = (x + 0.5) * scale - 0.5
            x0 = max(0, int(sx // 1))
            x1 = min(src_size - 1, x0 + 1)
            wx = max(0.0, min(1.0, sx - x0))
            v00 = pixels48[y0 * src_size + x0]
            v01 = pixels48[y0 * src_size + x1]
            v10 = pixels48[y1 * src_size + x0]
            v11 = pixels48[y1 * src_size + x1]
            val = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11)
            out[y * dst_size + x] = max(0, min(255, int(round(val))))
    return out


def _dung_run_mac_dinh() -> Path | None:
    """Tự dò run mới nhất có `probs_test.npy` trong `results/runs/`."""
    if not RUNS_DIR.is_dir():
        return None
    ung_vien = sorted(
        (p for p in RUNS_DIR.iterdir()
         if p.is_dir() and (p / "probs_test.npy").is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return ung_vien[0] if ung_vien else None


def _so_lop_tu_ten(path: Path) -> int | None:
    ket_qua = path / "results.json"
    if ket_qua.is_file():
        try:
            du_lieu = json.loads(ket_qua.read_text(encoding="utf-8"))
            so = du_lieu.get("num_classes") or du_lieu.get("model", {}).get("num_classes")
            if so:
                return int(so)
        except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
            pass
    return None


def _diem_anh_mat(anh_path: Path) -> list[int] | None:
    """Đọc ảnh PNG xám -> list pixel 48x48 (dùng Pillow nếu có)."""
    try:
        from PIL import Image  # noqa: PLC0415 - import động, tuỳ chọn
    except ImportError:
        return None
    try:
        with Image.open(anh_path) as im:
            im = im.convert("L").resize((48, 48))
            return list(im.getdata())
    except OSError:
        return None


def _nap_xac_suat(run_dir: Path) -> dict[int, float]:
    """Đọc `probs_test.npy` -> {lớp: xác suất trung bình của lớp đó} (để hiển thị `runsConfidence`)."""
    probs_path = run_dir / "probs_test.npy"
    if not probs_path.is_file():
        return {}
    try:
        import numpy as np  # noqa: PLC0415 - import động

        probs = np.load(probs_path)
        return {int(i): float(probs[:, i].mean()) for i in range(probs.shape[1])}
    except (OSError, ValueError):
        return {}


def _tim_file_theo_lop(thu_muc: Path, so_lop: int, duoi: str) -> dict[int, Path]:
    """Tìm 1 file cho mỗi lớp theo số trong tên (`label3`, `_3_`, `-3-`...)."""
    ket_qua: dict[int, Path] = {}
    if not thu_muc.is_dir():
        return ket_qua
    for p in sorted(thu_muc.rglob("*")):
        if not p.is_file() or p.suffix.lower() != duoi:
            continue
        nhan = None
        khop = re.search(r"label[_-]?(\d+)", p.stem, re.IGNORECASE)
        if khop is None:
            khop = re.search(r"[_-](\d+)[_-]", p.stem)
        if khop:
            nhan = int(khop.group(1))
        if nhan is not None and 0 <= nhan < so_lop and nhan not in ket_qua:
            ket_qua[nhan] = p
    return ket_qua


def main():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__,
                                            formatter_class=argparse.RawDescriptionHelpFormatter)
    bo_phan_tich.add_argument("--face-run", help="Thư mục run nhánh mặt (có probs_test.npy)")
    bo_phan_tich.add_argument("--audio-run", help="Thư mục run nhánh tiếng (có probs_test.npy)")
    tham_so = bo_phan_tich.parse_args()

    FACE_OUT.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)

    run_mat = Path(tham_so.face_run) if tham_so.face_run else _dung_run_mac_dinh()
    run_tieng = Path(tham_so.audio_run) if tham_so.audio_run else _dung_run_mac_dinh()
    if run_mat is None or run_tieng is None:
        raise SystemExit(
            "[LỖI] Không tìm thấy run nào có probs_test.npy trong results/runs/.\n"
            "        Hãy chạy evaluate trước, hoặc truyền --face-run / --audio-run."
        )

    so_lop = _so_lop_tu_ten(run_mat) or 7
    print(f"[INFO] Run mặt   : {run_mat}")
    print(f"[INFO] Run tiếng : {run_tieng}")
    print(f"[INFO] Số lớp    : {so_lop}")

    # ---------------- Ảnh mặt ----------------
    anh_theo_lop = _tim_file_theo_lop(FACE_DIR, so_lop, ".png")
    xac_suat_mat = _nap_xac_suat(run_mat)
    face_samples = []
    for cls_idx, (emo_key, emo_vi) in enumerate(EMOTIONS):
        if cls_idx >= so_lop:
            break
        src = anh_theo_lop.get(cls_idx)
        if src is None:
            print(f"[BỎ QUA] không tìm thấy ảnh lớp {cls_idx} trong {FACE_DIR}")
            continue
        px48 = _diem_anh_mat(src)
        if px48 is None:
            print(f"[BỎ QUA] cần Pillow để đọc {src.name}")
            continue
        px192 = bilinear_upscale_u8(px48, 48, 192)
        fname = f"face_{cls_idx}_{emo_key}.png"
        write_grayscale_png(FACE_OUT / fname, 192, 192, px192)
        face_samples.append({
            "id": f"face-{emo_key}",
            "emotion": emo_key,
            "labelVi": emo_vi,
            "url": f"/demo_samples/faces/{fname}",
            "dataset": "Face-10K Test Split",
            "runsConfidence": round(xac_suat_mat.get(cls_idx, 0.0), 4),
        })
        print(f"[FACE] {fname} <- {src.name}")

    # ---------------- Giọng nói ----------------
    wav_theo_lop = _tim_file_theo_lop(AUDIO_DIR, so_lop, ".wav")
    xac_suat_tieng = _nap_xac_suat(run_tieng)
    audio_samples = []
    for cls_idx, (emo_key, emo_vi) in enumerate(EMOTIONS):
        if cls_idx >= so_lop:
            break
        wav = wav_theo_lop.get(cls_idx)
        if wav is None:
            print(f"[BỎ QUA] không tìm thấy wav lớp {cls_idx} trong {AUDIO_DIR}")
            continue
        fname = f"voice_{cls_idx}_{emo_key}.wav"
        shutil.copyfile(wav, AUDIO_OUT / fname)
        audio_samples.append({
            "id": f"voice-{emo_key}",
            "emotion": emo_key,
            "labelVi": emo_vi,
            "url": f"/demo_samples/audio/{fname}",
            "dataset": "Audio-10K Val Split",
            "runsConfidence": round(xac_suat_tieng.get(cls_idx, 0.0), 4),
        })
        print(f"[AUDIO] {fname} <- {wav.name}")

    manifest = {"faces": face_samples, "voices": audio_samples}
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'manifest.json'} — {len(face_samples)} ảnh, {len(audio_samples)} audio")


if __name__ == "__main__":
    main()
