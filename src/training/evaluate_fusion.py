"""Late fusion geometric hai nhánh mặt + tiếng, ghép cặp theo nhãn.

``face_test`` (RAF-DB) và ``audio_test`` (TESS) là hai tập độc lập, không có cặp
ảnh+giọng của cùng một người. Fusion ở đây ghép ngẫu nhiên (seed cố định) một
mẫu mặt và một mẫu tiếng **cùng nhãn thật**, rồi hợp nhất xác suất bằng trung
bình hình học có trọng số:

    p_fused ∝ p_face ** w_face * p_audio ** (1 - w_face)

Trọng số ``w_face`` được chọn trên **validation** (lưới 0,0–1,0), sau đó áp
một lần sang test. Checkpoint và độ lệch logit lấy đúng như
``calibrate_logits.py`` đã chốt. File kết quả ghi rõ đây là ghép cặp mô phỏng
theo nhãn, không phải mẫu đồng thời thật.

Ví dụ:
    python -m src.training.evaluate_fusion --run-dir results/training/20270102-065805
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from ..data.common import EMOTIONS
from ..data.datasets.dataloaders import audio_loader, face_loader
from ..models import build_audio_model, build_face_model
from .metrics import compute_metrics


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _branch_setup(run_dir: Path, branch: str, calibration: dict[str, Any]):
    summary = _load_json(run_dir / branch / "train_summary.json")
    cal = calibration.get("branches", {}).get(branch, {})
    chosen_kind = str(cal.get("chosen_checkpoint_kind") or "best")
    ckpt_name = "best_ema.pt" if chosen_kind == "best_ema" else "best.pt"
    bias = np.zeros(7)
    if cal.get("apply_bias_on_test"):
        bias = np.asarray(cal.get("logit_bias_list", [0.0] * 7), dtype=float)
    if branch == "face":
        norm = str(summary.get("face_normalization") or "imagenet"); gray = bool(summary.get("grayscale", False))
        loaders = {
            "validation": face_loader("face_train", "validation", 64, 0, norm, original_only=True, grayscale=gray),
            "test": face_loader("face_test", "test", 64, 0, norm, original_only=True, grayscale=gray),
        }
        builder = lambda: build_face_model(pretrained=False)  # noqa: E731
    else:
        norm = str(summary.get("audio_normalization") or "dataset")
        loaders = {
            "validation": audio_loader("audio_train", "validation", 64, 0, normalization=norm, domain_augment=False, original_only=True),
            "test": audio_loader("audio_test", "test", 64, 0, normalization=norm, domain_augment=False, original_only=True),
        }
        builder = build_audio_model
    tta_flip = bool(summary.get("face_tta_flip", False)) if branch == "face" else False
    return loaders, builder, run_dir / branch / ckpt_name, bias, tta_flip


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _collect_probs(model: nn.Module, loader, bias: np.ndarray, device: torch.device, tta_flip: bool = False):
    model.eval(); probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            xb = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(xb)
                if tta_flip and xb.ndim == 4:
                    logits = 0.5 * (logits + model(torch.flip(xb, dims=[3])))
                logits = logits.float().cpu().numpy()
            probs.append(_softmax(logits + bias)); labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def pair_by_label_indices(y_face: np.ndarray, y_audio: np.ndarray, seed: int = 42):
    """Ghép mỗi mẫu mặt với một mẫu tiếng cùng nhãn, seed cố định.

    Mẫu tiếng được rút theo vòng lặp đã xáo trộn trong từng lớp; lớp thiếu
    mẫu tiếng sẽ bị ghi vào danh sách bỏ qua.
    """
    rng = np.random.default_rng(seed)
    audio_by_label: dict[int, list[int]] = {}
    for c in range(7):
        idx = np.where(y_audio == c)[0]
        if len(idx):
            order = rng.permutation(idx)
            audio_by_label[c] = order.tolist()
    pairs, skipped = [], []
    counters: dict[int, int] = {c: 0 for c in audio_by_label}
    for fi, label in enumerate(y_face.tolist()):
        if label not in audio_by_label:
            if label not in skipped:
                skipped.append(int(label))
            continue
        k = counters[label]
        ai = audio_by_label[label][k % len(audio_by_label[label])]
        counters[label] += 1
        pairs.append((fi, int(ai), int(label)))
    return pairs, skipped


def geometric_fuse(p_face: np.ndarray, p_audio: np.ndarray, w_face: float) -> np.ndarray:
    eps = 1e-3  # sàn xác suất: không để một nhánh triệt tiêu lớp mà nhánh kia bắt đúng
    log_fused = w_face * np.log(np.maximum(p_face, eps)) + (1.0 - w_face) * np.log(np.maximum(p_audio, eps))
    fused = np.exp(log_fused - log_fused.max(axis=1, keepdims=True))
    return fused / np.maximum(fused.sum(axis=1, keepdims=True), eps)


def _metrics_block(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    m = compute_metrics(y_true.tolist(), pred.tolist(), num_classes=7)
    mat = [[0] * 7 for _ in range(7)]
    for t, p in zip(y_true.tolist(), pred.tolist()):
        mat[int(t)][int(p)] += 1
    arr = np.asarray(mat)
    return {
        "accuracy": float(m["accuracy"]), "macro_f1": float(m["macro_f1"]),
        "macro_precision": float(m["macro_precision"]), "macro_recall": float(m["macro_recall"]),
        "per_class_f1": {EMOTIONS[i]: float(m["per_class_f1"][i]) for i in range(7)},
        "per_class_recall": {EMOTIONS[i]: float(arr[i, i] / arr[i].sum()) if arr[i].sum() else 0.0 for i in range(7)},
        "support": {EMOTIONS[i]: int(m["support"][i]) for i in range(7)},
        "confusion_matrix_rows_true_cols_pred": mat,
    }


def _plot(matrix, title: str, out_png: Path) -> None:
    arr = np.asarray(matrix, dtype=float)
    row_pct = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, data, fmt, ttl in [(axes[0], arr, "{:.0f}", "Số mẫu (hàng thật, cột đoán)"),
                               (axes[1], row_pct, "{:.1f}%", "% theo hàng thật")]:
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=max(float(data.max()), 1.0))
        ax.set_xticks(range(7), EMOTIONS, rotation=35, ha="left"); ax.set_yticks(range(7), EMOTIONS)
        ax.set_xlabel("Nhãn fusion đoán"); ax.set_ylabel("Nhãn thật"); ax.set_title(ttl)
        thresh = float(data.max()) * 0.55 if data.size else 0.0
        for i in range(7):
            for j in range(7):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax)
    fig.suptitle(title, fontsize=13); fig.tight_layout(); fig.savefig(out_png, dpi=160); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Late fusion geometric mặt+tiếng, chọn trọng số trên validation rồi mới áp sang test.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Đã chọn --device cuda nhưng máy không có GPU/CUDA khả dụng.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 4)))

    run_dir = args.run_dir.resolve()
    out_dir = (args.out_dir or (run_dir / "fusion")).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    calibration = _load_json(run_dir / "calibration_results.json")

    collected: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    ckpt_info: dict[str, Any] = {}
    for branch in ("face", "audio"):
        loaders, builder, ckpt, bias, tta_flip = _branch_setup(run_dir, branch, calibration)
        if not ckpt.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt}")
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model = builder(); model.load_state_dict(ck["model_state_dict"], strict=True); model.to(device).eval()
        ckpt_info[branch] = {"path": ckpt.as_posix(), "epoch": ck.get("epoch"), "kind": ck.get("checkpoint_kind"),
                             "bias_applied": bool(float(np.abs(bias).sum()) > 0)}
        collected[branch] = {}
        for split, loader in loaders.items():
            collected[branch][split] = _collect_probs(model, loader, bias, device, tta_flip=tta_flip)
            print(f"[{branch}/{split}] probs={collected[branch][split][0].shape}", flush=True)

    paired: dict[str, dict[str, Any]] = {}
    for split in ("validation", "test"):
        pf, yf = collected["face"][split]; pa, ya = collected["audio"][split]
        pairs, skipped = pair_by_label_indices(yf, ya, seed=args.seed)
        if not pairs:
            raise RuntimeError(f"Không ghép được cặp nào cho split {split}.")
        fi = np.array([p[0] for p in pairs]); ai = np.array([p[1] for p in pairs]); yt = np.array([p[2] for p in pairs])
        paired[split] = {"p_face": pf[fi], "p_audio": pa[ai], "y": yt, "n_pairs": len(pairs), "skipped_labels": skipped}
        print(f"[{split}] n_pairs={len(pairs)} skipped={skipped}", flush=True)

    grid = [round(i * 0.1, 1) for i in range(11)]
    val_scores = {}
    for w in grid:
        fused = geometric_fuse(paired["validation"]["p_face"], paired["validation"]["p_audio"], w)
        val_scores[w] = _metrics_block(paired["validation"]["y"], fused)
    best_w = max(val_scores, key=lambda w: val_scores[w]["macro_f1"])
    print(f"[fusion] trọng số mặt tốt nhất trên validation: w_face={best_w} macroF1={val_scores[best_w]['macro_f1']:.4f}", flush=True)

    results: dict[str, Any] = {
        "run_dir": run_dir.as_posix(), "device": str(device), "label_order": EMOTIONS,
        "method": "geometric", "pairing": "random_same_label_seed_fixed",
        "seed": args.seed, "checkpoints": ckpt_info,
        "note": ("Ghép cặp mô phỏng cùng nhãn vì face_test và audio_test là hai tập độc lập; "
                 "không phải mẫu ảnh+giọng đồng thời của cùng một người."),
        "face_weight_grid_validation": {str(w): {"macro_f1": val_scores[w]["macro_f1"], "accuracy": val_scores[w]["accuracy"]} for w in grid},
        "chosen_face_weight": best_w, "splits": {},
    }
    for split in ("validation", "test"):
        d = paired[split]
        fused_best = geometric_fuse(d["p_face"], d["p_audio"], best_w)
        fused_half = geometric_fuse(d["p_face"], d["p_audio"], 0.5)
        block = {
            "n_pairs": d["n_pairs"], "skipped_labels": d["skipped_labels"],
            "face_only": _metrics_block(d["y"], d["p_face"]),
            "audio_only": _metrics_block(d["y"], d["p_audio"]),
            "fusion_geometric_w_half": _metrics_block(d["y"], fused_half),
            "fusion_geometric_chosen": _metrics_block(d["y"], fused_best),
        }
        results["splits"][split] = block
        chosen = block["fusion_geometric_chosen"]
        out_png = out_dir / f"confusion_fusion_geometric_{split}.png"
        _plot(chosen["confusion_matrix_rows_true_cols_pred"],
              f"FUSION GEOMETRIC (w_face={best_w}) — {split}\nacc={chosen['accuracy']:.4f} macroF1={chosen['macro_f1']:.4f} n={d['n_pairs']}", out_png)
        print(f"[fusion/{split}] chosen acc={chosen['accuracy']:.4f} macroF1={chosen['macro_f1']:.4f} -> {out_png}", flush=True)
        print("  recall từng lớp:", chosen["per_class_recall"], flush=True)

    out_file = out_dir / "fusion_results.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Đã lưu {out_file}", flush=True)


if __name__ == "__main__":
    main()
