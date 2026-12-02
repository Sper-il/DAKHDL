"""CLI demo 1 lệnh: 1 ảnh + 1 WAV → cảm xúc dự đoán (Bước 4.2).

Dùng:
    python -m src.demo \
      --image data/processed/demo/face_01_label0_angry.png \
      --audio data/processed/demo/voice_01_label0_angry.wav \
      --face-ckpt results/runs/final_face/ckpt/best.pt \
      --audio-ckpt results/runs/final_audio/ckpt/best.pt \
      --w-face 0.5 --w-audio 0.5

Đầu ra:
    results/demo/<ts>/result.json   — emotion, confidence, probs_fused, latency
    results/demo/<ts>/index.html    — bản rút gọn offline của report.html

Nguyên tắc:
  - `num_classes` suy từ shape checkpoint, không hardcode 10.
  - Nhãn lấy từ `EMOTIONS` trong `src/models/fusion.py` (thứ tự khớp 2 nhánh).
  - Tiền xử lý ảnh: resize 48×48 grayscale, normalize mean/std 0,5.
  - Tiền xử lý âm: resample 16 kHz mono, pad/cắt 4 giây, mel 128×128.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.models.fusion import EMOTIONS, EMOTIONS_VI, fuse_probs

IMAGE_SIZE = 48
MEL_SIZE = 128
AUDIO_SEC = 4.0
SAMPLE_RATE = 16000


# ─────────────────────────────────────────────────────────────────────────────
# Tiền xử lý
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(path: str | Path):
    """Ảnh → tensor [1, 1, 48, 48], grayscale, normalize mean/std 0,5."""
    from PIL import Image

    img = Image.open(str(path)).convert("L").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5                      # normalize [-1, 1]
    t = torch.from_numpy(arr)[None, None, :]
    return t


def preprocess_audio(path: str | Path):
    """WAV → mel [1, 1, 128, 128] (đúng pipeline lúc train)."""
    import librosa
    import soundfile as sf

    from src.data.audio_dataset import N_FFT

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
    target = int(SAMPLE_RATE * AUDIO_SEC)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]

    mel = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_mels=MEL_SIZE,
                                         n_fft=N_FFT)
    mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    if mel.shape[1] < MEL_SIZE:
        mel = np.pad(mel, ((0, 0), (0, MEL_SIZE - mel.shape[1])))
    else:
        mel = mel[:, :MEL_SIZE]
    mean, std = float(mel.mean()), float(mel.std()) + 1e-6
    mel = (mel - mean) / std
    return torch.from_numpy(mel.astype(np.float32))[None, None, :]


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────
def infer_num_classes(state: dict, branch: str) -> int:
    """Suy `num_classes` từ shape checkpoint — không hardcode 10."""
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    keys = {
        "face": ["backbone.fc.weight", "fc.weight", "classifier.weight",
                 "head.weight", "head.1.weight"],
        "audio": ["head.5.weight", "head.4.weight", "head.3.weight",
                  "head.2.weight", "fc.weight", "classifier.weight",
                  "head.weight"],
    }.get(branch, [])
    for k in keys:
        if k in state and hasattr(state[k], "shape"):
            return int(state[k].shape[0])
    for v in state.values():
        if hasattr(v, "shape") and len(v.shape) == 2 and v.shape[0] > 1:
            return int(v.shape[0])
    raise ValueError(f"Khong suy duoc num_classes tu checkpoint {branch}")


def load_model(branch: str, ckpt_path: str, device: str):
    """Load model + suy num_classes từ checkpoint."""
    import yaml

    from src.models.architecture import build_model

    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    cfg = mc.get(branch, {})
    variant = cfg.get("variant")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    n_classes = infer_num_classes(state, branch)

    model = build_model(branch, variant=variant, num_classes=n_classes,
                        pretrained=False,
                        dropout=cfg.get("dropout", 0.3),
                        wav2vec2_cfg=cfg.get("wav2vec2"))
    model.load_state_dict(state)
    return model.to(device).eval(), n_classes, variant


# ─────────────────────────────────────────────────────────────────────────────
# Suy xuất
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer(model, tensor, device: str) -> np.ndarray:
    """Trả vector xác suất [C]."""
    logits = model(tensor.to(device))
    return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()


def _img_b64(path: str | Path, max_side: int = 240) -> str:
    """Nhúng ảnh nhỏ base64 cho index.html offline."""
    p = Path(path)
    if not p.exists():
        return ""
    try:
        from PIL import Image
        import io

        im = Image.open(p).convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            r = max_side / max(w, h)
            im = im.resize((int(w * r), int(h * r)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


CSS = """
:root{--bg:#0f1216;--card:#171c22;--fg:#e6edf3;--mut:#8b949e;
--ok:#3fb950;--acc:#58a6ff;--bd:#30363d}
*{box-sizing:border-box}
body{margin:0;padding:28px;background:var(--bg);color:var(--fg);
font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
line-height:1.55}
h1{margin:0 0 6px;font-size:26px}
.meta{color:var(--mut);font-size:13px;margin:2px 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;
padding:18px;margin:14px 0;max-width:900px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid var(--bd);padding:6px 10px;text-align:left}
th{background:#1c232c}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:8px;background:#1c232c;border-radius:4px;overflow:hidden}
.bar>span{display:block;height:100%;background:var(--acc)}
.hero{display:flex;gap:26px;align-items:center;flex-wrap:wrap}
.hero .emo{font-size:44px;font-weight:800;color:var(--acc)}
.hero .conf{font-size:22px;font-variant-numeric:tabular-nums}
code{background:#1c232c;padding:1px 6px;border-radius:4px;font-size:13px}
figure{margin:0;text-align:center}
figure img{max-width:100%;border-radius:8px;border:1px solid var(--bd)}
figcaption{color:var(--mut);font-size:12px;margin-top:5px}
"""


def build_index_html(result: dict, image_path: str | None,
                     audio_path: str | None) -> str:
    """Dựng index.html offline 100% (không CDN, CSS inline, ảnh base64)."""
    probs = result.get("probs_fused", [])
    n = len(probs)
    names = EMOTIONS[:n]
    vi = EMOTIONS_VI[:n]

    rows = []
    for i, (nm, v) in enumerate(zip(names, probs)):
        rows.append(
            f"<tr><td>{i}</td><td>{html.escape(nm)}</td>"
            f"<td>{html.escape(vi[i])}</td>"
            f"<td class='num'>{v:.4f}</td>"
            f"<td style='width:38%'><div class='bar'>"
            f"<span style='width:{max(v, 0) * 100:.1f}%'></span></div></td></tr>")

    face_img = ""
    if image_path:
        b64 = _img_b64(image_path)
        if b64:
            face_img = (f"<figure><img src='data:image/jpeg;base64,{b64}'>"
                        f"<figcaption>Ảnh vào — "
                        f"{html.escape(Path(image_path).name)}</figcaption></figure>")

    parts = [
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Kết quả Demo — Emotion Fusion</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>Kết quả Demo — Dự đoán cảm xúc đa phương tiện</h1>",
        f"<p class='meta'>Thời điểm: {html.escape(str(result.get('time', '-')))}"
        f" &nbsp;|&nbsp; Thiết bị: {html.escape(str(result.get('device', '-')))}"
        f" &nbsp;|&nbsp; w_face={result.get('w_face', '-')}"
        f" / w_audio={result.get('w_audio', '-')}</p>",
        "<div class='card'><div class='hero'>",
        f"<div class='emo'>{html.escape(result.get('emotion_vi', ''))}</div>",
        f"<div><div class='conf'>{result.get('confidence', 0):.4f}</div>"
        f"<div class='meta'>độ tin cậy &nbsp;|&nbsp; "
        f"{html.escape(result.get('emotion', ''))}</div></div>",
        face_img,
        "</div></div>",
        "<div class='card'><h2>Phân bố xác suất sau fusion</h2>",
        "<table><tr><th>ID</th><th>Nhãn</th><th>Tiếng Việt</th>"
        "<th class='num'>Xác suất</th><th></th></tr>",
        "".join(rows),
        "</table></div>",
        "<div class='card'><h2>Thông tin kỹ thuật</h2><table>",
        f"<tr><td>Ảnh vào</td><td><code>{html.escape(str(image_path or '-'))}</code></td></tr>",
        f"<tr><td>Âm thanh vào</td><td><code>{html.escape(str(audio_path or '-'))}</code></td></tr>",
        f"<tr><td>Checkpoint mặt</td><td><code>{html.escape(str(result.get('face_ckpt', '-')))}</code></td></tr>",
        f"<tr><td>Checkpoint tiếng</td><td><code>{html.escape(str(result.get('audio_ckpt', '-')))}</code></td></tr>",
        f"<tr><td>Variant mặt</td><td><code>{html.escape(str(result.get('face_variant', '-')))}</code></td></tr>",
        f"<tr><td>Variant tiếng</td><td><code>{html.escape(str(result.get('audio_variant', '-')))}</code></td></tr>",
        f"<tr><td>Thời gian suy luận</td><td class='num'>{result.get('inference_time_ms', 0):.2f} ms</td></tr>",
        f"<tr><td>Số lớp</td><td class='num'>{n}</td></tr>",
        "</table></div>",
        "</body></html>",
    ]
    return "".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# Hàm chính
# ─────────────────────────────────────────────────────────────────────────────
def run_demo(image_path: str | None, audio_path: str | None,
             face_ckpt: str, audio_ckpt: str,
             out_dir: str | Path | None = None,
             w_face: float = 0.5, w_audio: float = 0.5,
             device: str = "auto") -> dict:
    """Chạy demo và ghi result.json + index.html."""
    if not image_path and not audio_path:
        raise ValueError("can it nhat --image hoac --audio")
    if w_face + w_audio <= 0:
        raise ValueError("w_face + w_audio phai > 0")
    # chuan hoa trong so de tong = 1
    total = w_face + w_audio
    w_face, w_audio = w_face / total, w_audio / total

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(out_dir) if out_dir else Path("results/demo") / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    p_face = np.zeros(10, dtype=np.float32)
    p_audio = np.zeros(10, dtype=np.float32)

    # --- nhánh mặt ---
    if image_path:
        face_model, n_face, face_variant = load_model("face", face_ckpt, device)
        img_t = preprocess_image(image_path)
        p_face = infer(face_model, img_t, device)
    else:
        n_face, face_variant = 10, None

    # --- nhánh tiếng ---
    if audio_path:
        audio_model, n_audio, audio_variant = load_model("audio", audio_ckpt,
                                                        device)
        mel_t = preprocess_audio(audio_path)
        p_audio = infer(audio_model, mel_t, device)
    else:
        n_audio, audio_variant = 10, None

    # --- fusion ---
    p_fused = np.asarray(fuse_probs(p_face, p_audio, w_face, w_audio))
    n = p_fused.shape[0]
    idx = int(p_fused.argmax())
    result = {
        "time": ts,
        "device": device,
        "emotion": EMOTIONS[idx] if idx < len(EMOTIONS) else f"class_{idx}",
        "emotion_vi": (EMOTIONS_VI[idx] if idx < len(EMOTIONS_VI) else ""),
        "confidence": float(p_fused[idx]),
        "probs_fused": [float(v) for v in p_fused],
        "probs_face": [float(v) for v in p_face],
        "probs_audio": [float(v) for v in p_audio],
        "w_face": float(w_face),
        "w_audio": float(w_audio),
        "face_ckpt": face_ckpt,
        "audio_ckpt": audio_ckpt,
        "face_variant": face_variant,
        "audio_variant": audio_variant,
        "n_classes": int(n),
        "image": image_path,
        "audio": audio_path,
    }

    # đo latency (chỉ suy luận, không tính I/O)
    t0 = time.perf_counter()
    if image_path:
        infer(face_model, preprocess_image(image_path), device)
    if audio_path:
        infer(audio_model, preprocess_audio(audio_path), device)
    result["inference_time_ms"] = (time.perf_counter() - t0) * 1000.0

    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "index.html").write_text(
        build_index_html(result, image_path, audio_path), encoding="utf-8")

    print(f"\n=== DEMO ===")
    print(f"  Cảm xúc   : {result['emotion']} ({result['emotion_vi']})")
    print(f"  Tin cậy   : {result['confidence']:.4f}")
    print(f"  Latency   : {result['inference_time_ms']:.1f} ms")
    print(f"  w_face    : {result['w_face']:.3f} / w_audio {result['w_audio']:.3f}")
    print(f"  Kết quả   : {out_dir / 'result.json'}")
    print(f"  HTML      : {out_dir / 'index.html'}")
    return result


def main():
    p = argparse.ArgumentParser(
        description="Demo 1 lenh: anh + wav -> cam xuc")
    p.add_argument("--image", default=None, help="Duong dan anh (PNG/JPG)")
    p.add_argument("--audio", default=None, help="Duong dan file WAV")
    p.add_argument("--face-ckpt", default="results/runs/final_face/ckpt/best.pt")
    p.add_argument("--audio-ckpt",
                   default="results/runs/final_audio/ckpt/best.pt")
    p.add_argument("--w-face", type=float, default=0.5)
    p.add_argument("--w-audio", type=float, default=0.5)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    if not args.image and not args.audio:
        p.error("can it nhat --image hoac --audio")

    run_demo(args.image, args.audio, args.face_ckpt, args.audio_ckpt,
             args.out_dir, args.w_face, args.w_audio, args.device)


if __name__ == "__main__":
    main()
