#!/usr/bin/env python3
"""
Trích xuất bộ mẫu kiểm thử chuẩn cho cả 10 lớp cảm xúc SAU KHI ĐÁNH GIÁ TEST ĐÃ HOÀN TẤT:
  - 10 ảnh khuôn mặt thực tế từ `face_10k/test`
  - 10 tệp giọng nói WAV 16kHz thực tế từ `audio_test_locked_manifest.csv`
Lưu gọn vào `web/public/demo_samples/` kèm `manifest.json` để giao diện Web test 1-click trên mọi thiết bị.
"""
import csv
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "web" / "public" / "demo_samples"
FACE_OUT = OUT_DIR / "faces"
AUDIO_OUT = OUT_DIR / "audio"

EMOTIONS = [
    ("angry", "Giận dữ"),
    ("disgust", "Ghê tởm"),
    ("fear", "Sợ hãi"),
    ("happy", "Vui vẻ"),
    ("sad", "Buồn"),
    ("surprise", "Ngạc nhiên"),
    ("neutral", "Trung tính"),
    ("contempt", "Khinh bỉ"),
    ("boredom", "Chán nản"),
    ("excited", "Hào hứng"),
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
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")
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


def main():
    FACE_OUT.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)

    face_probs = np.load(ROOT / "runs" / "face_cnn_combined_10c" / "probs_test.npy")
    face_imgs = np.load(ROOT / "data" / "processed" / "face_10k_packed" / "face_test_u8.npy")
    face_labels = np.load(ROOT / "data" / "processed" / "face_10k_packed" / "face_test_labels.npy")

    face_samples = []
    for cls_idx, (emo_key, emo_vi) in enumerate(EMOTIONS):
        cand_idx = np.where(face_labels == cls_idx)[0]
        # Chọn mẫu dự đoán đúng tiêu biểu của lớp đó trong tập test
        best_i = int(cand_idx[int(np.argmax(face_probs[cand_idx, cls_idx]))])
        best_conf = float(face_probs[best_i, cls_idx])

        px48 = face_imgs[best_i].reshape(-1).tolist()
        px192 = bilinear_upscale_u8(px48, 48, 192)
        fname = f"face_{cls_idx}_{emo_key}.png"
        write_grayscale_png(FACE_OUT / fname, 192, 192, px192)
        face_samples.append({
            "id": f"face-{emo_key}",
            "emotion": emo_key,
            "labelVi": emo_vi,
            "url": f"/demo_samples/faces/{fname}",
            "dataset": "Face-10K Test Split",
            "runsConfidence": round(best_conf, 4),
        })
        print(f"[FACE] {fname} -> test_idx={best_i}, runs_conf={best_conf:.4f}")

    audio_probs = np.load(ROOT / "runs" / "audio_cnn_combined_10c" / "probs_test.npy")
    audio_rows = []
    with open(ROOT / "data" / "splits" / "audio_test_locked_manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            audio_rows.append(row)

    audio_samples = []
    for cls_idx, (emo_key, emo_vi) in enumerate(EMOTIONS):
        best_i = -1
        best_conf = -1.0
        for i, row in enumerate(audio_rows):
            if int(row["label"]) == cls_idx:
                p = float(audio_probs[i, cls_idx])
                if p > best_conf:
                    best_conf = p
                    best_i = i

        chosen = audio_rows[best_i]
        src_wav = ROOT / chosen["wav_path"]
        fname = f"voice_{cls_idx}_{emo_key}.wav"
        shutil.copyfile(src_wav, AUDIO_OUT / fname)
        audio_samples.append({
            "id": f"voice-{emo_key}",
            "emotion": emo_key,
            "labelVi": emo_vi,
            "url": f"/demo_samples/audio/{fname}",
            "dataset": f"Audio-10K Test ({chosen['speaker']})",
            "runsConfidence": round(best_conf, 4),
        })
        print(f"[AUDIO] {fname} -> test_idx={best_i}, runs_conf={best_conf:.4f}")

    manifest = {
        "faces": face_samples,
        "voices": audio_samples,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
