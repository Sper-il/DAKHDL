"""Đánh giá late fusion (mặt + tiếng) — Bước 2.3 trong `docs/plan_remaining.md`.

Vấn đề cốt lõi: test set của nhánh mặt và nhánh tiếng là **hai bộ mẫu khác
nhau** (nguồn dữ liệu, số lượng, thứ tự đều không trùng). Không thể ghép theo
vị trí. Cách duy nhất khả thi trong phạm vi dữ liệu hiện có là **ghép cặp giả
lập theo label**: mỗi mẫu mặt được ghép với một mẫu tiếng **cùng nhãn cảm
xúc**, chọn ngẫu nhiên với `seed` cố định.

⚠️ Đây là ghép cặp **giả lập** — hai mẫu đến từ hai người khác nhau, không
phải cùng một người. Kết quả fusion vì vậy phải được diễn giải là "tín hiệu
bổ trợ của 2 modality" chứ không phải "độ chính xác của một hệ thống đa
phương tiện trên cùng chủ thể". Mọi metadata này đều được ghi lại trong
`metrics.json` để người đọc không hiểu nhầm.

Nguyên tắc bất di bất dịch (theo `docs/plan_remaining.md`):
  - **Trọng số fusion chỉ được chọn trên val**, tuyệt đối không tune trên test.
  - Test set chỉ dùng để báo cáo số liệu cuối cùng, 1 lần.

CLI:
    python -m src.evaluation.fusion_eval \
        --face-ckpt  results/runs/final_face/ckpt/best.pt \
        --audio-ckpt results/runs/final_audio/ckpt/best.pt \
        --face-val-csv data/splits/face_hq_val.csv \
        --audio-val-csv data/splits/audio_wav_hq_val.csv \
        --face-test-csv data/splits/face_hq_test.csv \
        --audio-test-csv data/splits/audio_wav_hq_test.csv \
        --run-dir results/runs/fusion
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Trọng số fusion được quét trên val (P3 trong plan_remaining)
DEFAULT_WEIGHT_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Ghép cặp giả lập theo label
# ─────────────────────────────────────────────────────────────────────────────
def pair_by_label(face_df, audio_df, seed: int = 42,
                  n_pairs: int | None = None):
    """Ghép mỗi mẫu mặt với 1 mẫu tiếng **cùng label**.

    Args:
        face_df: DataFrame có cột label (+ filepath).
        audio_df: DataFrame có cột label (+ filepath).
        seed: seed ngẫu nhiên để tái tạo được.
        n_pairs: giới hạn số cặp (None = dùng hết).

    Returns:
        (pairs_df, meta) — pairs_df có cột ``face_idx``, ``audio_idx``,
        ``label``; meta ghi lại cách ghép để tái tạo.
    """
    rng = np.random.default_rng(seed)

    face_labels = face_df["label"].to_numpy()
    audio_labels = audio_df["label"].to_numpy()

    # nhóm chỉ số của nhánh tiếng theo label
    audio_by_label: dict[int, np.ndarray] = {}
    for lab in np.unique(audio_labels):
        audio_by_label[int(lab)] = np.flatnonzero(audio_labels == lab)

    face_rows, audio_rows, labels = [], [], []
    skipped: dict[int, int] = {}

    # xáo trộn chỉ số mặt để ghép ngẫu nhiên, tránh thiên lệch theo thứ tự file
    for fi in rng.permutation(len(face_df)):
        lab = int(face_labels[fi])
        pool = audio_by_label.get(lab)
        if pool is None or len(pool) == 0:
            skipped[lab] = skipped.get(lab, 0) + 1
            continue
        ai = int(rng.choice(pool))
        face_rows.append(int(fi))
        audio_rows.append(ai)
        labels.append(lab)

    if n_pairs is not None and len(face_rows) > n_pairs:
        keep = rng.choice(len(face_rows), size=n_pairs, replace=False)
        keep.sort()
        face_rows = [face_rows[i] for i in keep]
        audio_rows = [audio_rows[i] for i in keep]
        labels = [labels[i] for i in keep]

    import pandas as pd
    pairs = pd.DataFrame({
        "face_idx": face_rows,
        "audio_idx": audio_rows,
        "label": labels,
    })
    meta = {
        "pairing": "random_same_label",
        "n_pairs": int(len(pairs)),
        "seed": int(seed),
        "note": ("Ghép cặp GIẢ LẬP: mỗi mẫu mặt ghép với mẫu tiếng cùng "
                 "label nhưng đến từ người khác nhau. Không phải cùng chủ thể."),
        "skipped_by_label": {str(k): v for k, v in sorted(skipped.items())},
    }
    return pairs, meta


# ─────────────────────────────────────────────────────────────────────────────
# 2. Suy số lớp + load model
# ─────────────────────────────────────────────────────────────────────────────
def infer_num_classes(state: dict, branch: str) -> int:
    """Suy `num_classes` từ shape checkpoint — không hardcode 10."""
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    candidates = {
        "face": ["backbone.fc.weight", "fc.weight", "classifier.weight",
                 "head.weight", "head.1.weight"],
        "audio": ["head.5.weight", "head.4.weight", "head.3.weight",
                  "head.2.weight", "fc.weight", "classifier.weight",
                  "head.weight"],
    }
    keys = candidates.get(branch, [])
    for k in keys:
        if k in state and hasattr(state[k], "shape"):
            return int(state[k].shape[0])
    # fallback: tensor 2D dau tien trong state dict
    for v in state.values():
        if hasattr(v, "shape") and len(v.shape) == 2 and v.shape[0] > 1:
            return int(v.shape[0])
    raise ValueError(f"Khong suy duoc num_classes tu checkpoint nhanh {branch}")


def load_branch_model(branch: str, ckpt_path: str, device: str,
                      num_classes: int | None = None):
    """Load model nhánh face/audio từ checkpoint."""
    import yaml

    from src.models.architecture import build_model

    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    cfg = mc.get(branch, {})
    variant = cfg.get("variant")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if num_classes is None:
        num_classes = infer_num_classes(state, branch)

    model = build_model(branch, variant=variant, num_classes=num_classes,
                        pretrained=False,
                        dropout=cfg.get("dropout", 0.3),
                        input_size=int(cfg.get("input_size", 48)),
                        wav2vec2_cfg=cfg.get("wav2vec2"))
    model.load_state_dict(state)
    logger.info(f"load {branch}: variant={variant} num_classes={num_classes}")
    return model.to(device).eval(), num_classes, variant


# ─────────────────────────────────────────────────────────────────────────────
# 3. Suy xuất xác suất
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict_probs(model, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Trả (probs [N, C], labels [N])."""
    probs, labels = [], []
    for batch in loader:
        x = None
        for key in ("image", "mel", "waveform"):
            if key in batch:
                x = batch[key]
                break
        if x is None:
            continue
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits.float(), dim=-1)
        probs.append(p.cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
    if not probs:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.concatenate(probs), np.concatenate(labels)


def build_pair_loader(branch: str, csv_path: str, variant: str, indices,
                      batch_size: int, num_workers: int, dataset_cls,
                      transform=None):
    """DataLoader chỉ gồm các mẫu có trong `indices` (đã xáo trộn thứ tự)."""
    import pandas as pd
    from torch.utils.data import DataLoader, Subset

    df = pd.read_csv(csv_path)
    sub = df.iloc[list(indices)].reset_index(drop=True)
    tmp = Path("_tmp_fusion_subset.csv")
    sub.to_csv(tmp, index=False)
    try:
        if branch == "face":
            ds = dataset_cls(str(tmp), transform=transform)
        else:
            ds = dataset_cls(str(tmp), mode="mel")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True)
    finally:
        if tmp.exists():
            tmp.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# 4. Fusion + quét trọng số trên val
# ─────────────────────────────────────────────────────────────────────────────
def fuse_and_score(p_face: np.ndarray, p_audio: np.ndarray,
                   y_true: np.ndarray, w_face: float) -> dict:
    """Gộp xác suất và tính metric."""
    from src.evaluation.metrics import compute_metrics
    from src.models.fusion import fuse_probs

    p_fused = fuse_probs(p_face, p_audio, w_face, 1.0 - w_face)
    p_fused = np.asarray(p_fused)
    y_pred = p_fused.argmax(axis=1)
    n_classes = max(p_fused.shape[1], 1)
    m = compute_metrics(y_true, y_pred, n_classes=n_classes)
    m["w_face"] = float(w_face)
    m["w_audio"] = float(1.0 - w_face)
    return m


def sweep_weights(p_face: np.ndarray, p_audio: np.ndarray, y_true: np.ndarray,
                  grid=DEFAULT_WEIGHT_GRID) -> tuple[float, list[dict]]:
    """Quét trọng số fusion **trên val** và trả về trọng số tốt nhất.

    Tiêu chí: `f1_macro` (khớp với tiêu chí chọn checkpoint của tuner).
    """
    rows = []
    for w in grid:
        m = fuse_and_score(p_face, p_audio, y_true, float(w))
        rows.append({
            "w_face": float(w),
            "w_audio": float(1.0 - w),
            "val_f1_macro": m["f1_macro"],
            "val_accuracy": m["accuracy"],
        })
    rows.sort(key=lambda r: (-r["val_f1_macro"], -r["val_accuracy"]))
    best = rows[0]["w_face"]
    logger.info("sweep fusion tren val:")
    for r in rows:
        logger.info(f"  w_face={r['w_face']:.2f} w_audio={r['w_audio']:.2f} "
                    f"F1={r['val_f1_macro']:.4f} acc={r['val_accuracy']:.4f}")
    return best, rows


# ─────────────────────────────────────────────────────────────────────────────
# 5. Hàm chính
# ─────────────────────────────────────────────────────────────────────────────
def run_fusion_eval(face_ckpt: str, audio_ckpt: str,
                    face_val_csv: str, audio_val_csv: str,
                    face_test_csv: str, audio_test_csv: str,
                    run_dir: str | Path,
                    device: str = "cpu", batch_size: int = 32,
                    num_workers: int = 4, seed: int = 42,
                    w_face: float | None = None,
                    weight_grid=DEFAULT_WEIGHT_GRID) -> dict:
    """Chạy trọn vẹn đánh giá fusion: sweep trên val → báo cáo trên test."""
    import pandas as pd

    from src.data.audio_dataset import AudioDataset
    from src.data.dataloaders import build_audio_loader
    from src.data.face_dataset import FaceDataset
    from src.data.transforms import build_val_face_transform
    from src.evaluation.metrics import compute_metrics
    from src.models.fusion import fuse_probs

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    face_val_df = pd.read_csv(face_val_csv)
    audio_val_df = pd.read_csv(audio_val_csv)
    face_test_df = pd.read_csv(face_test_csv)
    audio_test_df = pd.read_csv(audio_test_csv)

    # ── load model ──────────────────────────────────────────────────────
    face_model, n_face, face_variant = load_branch_model(
        "face", face_ckpt, device)
    audio_model, n_audio, audio_variant = load_branch_model(
        "audio", audio_ckpt, device)

    # ── ghép cặp val ────────────────────────────────────────────────────
    val_pairs, val_meta = pair_by_label(face_val_df, audio_val_df, seed=seed)
    logger.info(f"val pairs: {val_meta['n_pairs']}")

    face_val_loader = build_pair_loader(
        "face", face_val_csv, face_variant, val_pairs["face_idx"].tolist(),
        batch_size, num_workers, FaceDataset,
        transform=build_val_face_transform())
    audio_val_loader = build_pair_loader(
        "audio", audio_val_csv, audio_variant, val_pairs["audio_idx"].tolist(),
        batch_size, num_workers, AudioDataset)

    pf_v, yf_v = predict_probs(face_model, face_val_loader, device)
    pa_v, ya_v = predict_probs(audio_model, audio_val_loader, device)
    assert len(yf_v) == len(ya_v), "so mau 2 nhanh val lech nhau"
    y_val = np.asarray(yf_v)

    # metric từng nhánh trên chính tập cặp (để so sánh công bằng)
    face_only_val = compute_metrics(y_val, pf_v.argmax(axis=1),
                                    n_classes=pf_v.shape[1])
    audio_only_val = compute_metrics(y_val, pa_v.argmax(axis=1),
                                     n_classes=pa_v.shape[1])

    # ── sweep trọng số TRÊN VAL ─────────────────────────────────────────
    if w_face is None:
        best_w, sweep_rows = sweep_weights(pf_v, pa_v, y_val, weight_grid)
        weight_source = "swept_on_val"
    else:
        best_w = float(w_face)
        sweep_rows = []
        weight_source = "manual"
    logger.info(f"w_face chon = {best_w} (nguon: {weight_source})")

    # ── đánh giá trên TEST ──────────────────────────────────────────────
    test_pairs, test_meta = pair_by_label(face_test_df, audio_test_df, seed=seed)
    logger.info(f"test pairs: {test_meta['n_pairs']}")

    face_test_loader = build_pair_loader(
        "face", face_test_csv, face_variant, test_pairs["face_idx"].tolist(),
        batch_size, num_workers, FaceDataset,
        transform=build_val_face_transform())
    audio_test_loader = build_pair_loader(
        "audio", audio_test_csv, audio_variant, test_pairs["audio_idx"].tolist(),
        batch_size, num_workers, AudioDataset)

    t0 = time.perf_counter()
    pf_t, yf_t = predict_probs(face_model, face_test_loader, device)
    pa_t, ya_t = predict_probs(audio_model, audio_test_loader, device)
    infer_s = time.perf_counter() - t0
    assert len(yf_t) == len(ya_t), "so mau 2 nhanh test lech nhau"
    y_test = np.asarray(yf_t)

    face_only_test = compute_metrics(y_test, pf_t.argmax(axis=1),
                                     n_classes=pf_t.shape[1])
    audio_only_test = compute_metrics(y_test, pa_t.argmax(axis=1),
                                      n_classes=pa_t.shape[1])

    p_fused_test = np.asarray(fuse_probs(pf_t, pa_t, best_w, 1.0 - best_w))
    y_pred_fused = p_fused_test.argmax(axis=1)
    fusion_test = compute_metrics(y_test, y_pred_fused,
                                  n_classes=p_fused_test.shape[1])

    # latency end-to-end (2 nhánh + fusion) cho 1 cặp
    n_pairs_t = max(len(y_test), 1)
    e2e_latency_ms = infer_s / n_pairs_t * 1000.0

    best_single_val = max(face_only_val["f1_macro"], audio_only_val["f1_macro"])
    gain_vs_best = fusion_test["f1_macro"] - best_single_val

    result = {
        "time": time.strftime("%Y%m%d-%H%M"),
        "device": device,
        "checkpoints": {"face": face_ckpt, "audio": audio_ckpt},
        "variants": {"face": face_variant, "audio": audio_variant},
        "fusion_weights": {
            "w_face": best_w,
            "w_audio": float(1.0 - best_w),
            "source": weight_source,
            "selected_on": "val",
            "grid": list(weight_grid),
        },
        "weight_sweep_val": sweep_rows,
        "pairing": {"val": val_meta, "test": test_meta},
        "branches": {
            "face": {
                "accuracy": face_only_test["accuracy"],
                "f1_macro": face_only_test["f1_macro"],
                "n_samples": face_only_test["n_samples"],
                "val_accuracy": face_only_val["accuracy"],
                "val_f1_macro": face_only_val["f1_macro"],
                "confusion_matrix": face_only_test["confusion_matrix"],
                "per_class": face_only_test["per_class"],
            },
            "audio": {
                "accuracy": audio_only_test["accuracy"],
                "f1_macro": audio_only_test["f1_macro"],
                "n_samples": audio_only_test["n_samples"],
                "val_accuracy": audio_only_val["accuracy"],
                "val_f1_macro": audio_only_val["f1_macro"],
                "confusion_matrix": audio_only_test["confusion_matrix"],
                "per_class": audio_only_test["per_class"],
            },
            "fusion": {
                "accuracy": fusion_test["accuracy"],
                "f1_macro": fusion_test["f1_macro"],
                "n_samples": fusion_test["n_samples"],
                "val_f1_macro": (fuse_and_score(pf_v, pa_v, y_val, best_w)
                                 ["f1_macro"]),
                "w_face": best_w,
                "w_audio": float(1.0 - best_w),
                "confusion_matrix": fusion_test["confusion_matrix"],
                "per_class": fusion_test["per_class"],
            },
        },
        "e2e_latency_ms": e2e_latency_ms,
        "gain_vs_best_single_f1_macro": gain_vs_best,
        "notes": [
            ("Ghép cặp face/audio là GHÉP GIẢ LẬP theo label (random, "
             f"seed={seed}); 2 mẫu thuộc 2 người khác nhau."),
            ("Trọng số fusion được chọn trên val, không dùng test để tune."),
        ],
    }

    out_json = run_dir / "metrics.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    logger.info(f"metrics -> {out_json}")

    # bảng sweep dễ đọc
    import csv as _csv
    if sweep_rows:
        with open(run_dir / "weight_sweep_val.csv", "w", newline="",
                  encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

    # confusion matrix fusion
    try:
        from src.evaluation.__main__ import plot_confusion
        from src.models.fusion import EMOTIONS
        (run_dir / "plots").mkdir(parents=True, exist_ok=True)
        plot_confusion(fusion_test["confusion_matrix"],
                       run_dir / "plots" / "confusion_fusion.png",
                       "Confusion matrix — FUSION (test)")
        plot_confusion(face_only_test["confusion_matrix"],
                       run_dir / "plots" / "confusion_face.png",
                       "Confusion matrix — FACE (test)")
        plot_confusion(audio_only_test["confusion_matrix"],
                       run_dir / "plots" / "confusion_audio.png",
                       "Confusion matrix — AUDIO (test)")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"khong ve duoc confusion matrix: {exc}")

    # bảng tổng kết
    logger.info("\n===== KET QUA FUSION (test) =====")
    for name in ("face", "audio", "fusion"):
        b = result["branches"][name]
        logger.info(f"  {name:>7}: acc={b['accuracy']:.4f} "
                    f"F1-macro={b['f1_macro']:.4f}")
    logger.info(f"  gain so voi nhanh don tot nhat: {gain_vs_best:+.4f} F1")
    logger.info(f"  e2e latency: {e2e_latency_ms:.1f} ms/cap")
    logger.info(f"  w_face={best_w} w_audio={1 - best_w} (chon tren val)")

    return result


def main():
    p = argparse.ArgumentParser(
        description="Danh gia late fusion (mat + tieng)")
    p.add_argument("--face-ckpt", required=True)
    p.add_argument("--audio-ckpt", required=True)
    p.add_argument("--face-val-csv", default="data/splits/face_hq_val.csv")
    p.add_argument("--audio-val-csv",
                   default="data/splits/audio_wav_hq_val.csv")
    p.add_argument("--face-test-csv", default="data/splits/face_hq_test.csv")
    p.add_argument("--audio-test-csv",
                   default="data/splits/audio_wav_hq_test.csv")
    p.add_argument("--run-dir", default="results/runs/fusion")
    p.add_argument("--device", default="auto",
                   help="auto | cpu | cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--w-face", type=float, default=None,
                   help="Neu chi dinh, bo qua sweep (van luu vao metrics)")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    run_fusion_eval(
        face_ckpt=args.face_ckpt,
        audio_ckpt=args.audio_ckpt,
        face_val_csv=args.face_val_csv,
        audio_val_csv=args.audio_val_csv,
        face_test_csv=args.face_test_csv,
        audio_test_csv=args.audio_test_csv,
        run_dir=args.run_dir,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        w_face=args.w_face,
    )


if __name__ == "__main__":
    main()
