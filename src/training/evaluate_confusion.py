"""Vẽ confusion matrix validation+test cho một lần train (mặc định: dự đoán cuối).

Checkpoint và độ lệch logit được lấy đúng như ``calibrate_logits.py`` đã chốt:
nếu có ``calibration_results.json`` thì dùng checkpoint thắng trên validation và
chỉ cộng độ lệch khi ``apply_bias_on_test`` đúng. Nếu không có file hiệu chuẩn,
dùng ``best.pt`` và không cộng độ lệch.

Ví dụ:
    python -m src.training.evaluate_confusion --run-dir results/training/20270102-065805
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
        norm = str(summary.get("face_normalization") or "imagenet")
        gray = bool(summary.get("grayscale", False))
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
    return summary, loaders, builder, run_dir / branch / ckpt_name, bias, chosen_kind, tta_flip


def _predict(model: nn.Module, loader, bias: np.ndarray, device: torch.device, tta_flip: bool = False):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            xb = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(xb)
                if tta_flip and xb.ndim == 4:
                    logits = 0.5 * (logits + model(torch.flip(xb, dims=[3])))
                logits = logits.float().cpu().numpy()
            y_pred.extend(np.argmax(logits + bias, axis=1).tolist())
            y_true.extend(y.tolist())
    return y_true, y_pred


def _cm(y_true, y_pred) -> list[list[int]]:
    mat = [[0] * 7 for _ in range(7)]
    for t, p in zip(y_true, y_pred):
        mat[int(t)][int(p)] += 1
    return mat


def _plot(matrix, title: str, out_png: Path) -> None:
    arr = np.asarray(matrix, dtype=float)
    row_pct = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1) * 100
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, data, fmt, ttl in [
        (axes[0], arr, "{:.0f}", "Số mẫu (hàng thật, cột đoán)"),
        (axes[1], row_pct, "{:.1f}%", "% theo hàng thật"),
    ]:
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=max(float(data.max()), 1.0))
        ax.set_xticks(range(7), EMOTIONS, rotation=35, ha="left")
        ax.set_yticks(range(7), EMOTIONS)
        ax.set_xlabel("Nhãn model đoán"); ax.set_ylabel("Nhãn thật"); ax.set_title(ttl)
        thresh = float(data.max()) * 0.55 if data.size else 0.0
        for i in range(7):
            for j in range(7):
                ax.text(j, i, fmt.format(data[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(); fig.savefig(out_png, dpi=160); plt.close(fig)


def _breakdown(y_true, y_pred, groups) -> dict[str, Any]:
    out = {}
    for g in sorted(set(groups)):
        idx = [i for i, v in enumerate(groups) if v == g]
        if not idx:
            continue
        m = compute_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx], num_classes=7)
        rec = {}
        for li, lab in enumerate(EMOTIONS):
            sub = [i for i in idx if y_true[i] == li]
            if sub:
                rec[lab] = round(sum(1 for i in sub if y_pred[i] == li) / len(sub), 4)
        out[str(g)] = {"n": len(idx), "accuracy": round(float(m["accuracy"]), 4),
                       "macro_f1": round(float(m["macro_f1"]), 4), "per_class_recall": rec}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ confusion matrix validation+test theo đúng checkpoint/độ lệch đã chốt trên validation.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--branch", choices=["face", "audio", "both"], default="both")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Đã chọn --device cuda nhưng máy không có GPU/CUDA khả dụng.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 4)))

    run_dir = args.run_dir.resolve()
    out_dir = (args.out_dir or (run_dir / "confusion")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    calibration = _load_json(run_dir / "calibration_results.json")
    results: dict[str, Any] = {"run_dir": run_dir.as_posix(), "device": str(device),
                                "label_order": EMOTIONS, "branches": {}}
    for branch in (["face", "audio"] if args.branch == "both" else [args.branch]):
        _, loaders, builder, ckpt, bias, chosen_kind, tta_flip = _branch_setup(run_dir, branch, calibration)
        if not ckpt.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt}")
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model = builder(); model.load_state_dict(ck["model_state_dict"], strict=True); model.to(device).eval()
        info = {"path": ckpt.as_posix(), "epoch": ck.get("epoch"), "kind": ck.get("checkpoint_kind"),
                "chosen_by_calibration": chosen_kind,
                "logit_bias_applied": bias.tolist() if float(np.abs(bias).sum()) > 0 else None}
        results["branches"][branch] = {"checkpoint": info}
        for split, loader in loaders.items():
            y_true, y_pred = _predict(model, loader, bias, device, tta_flip=tta_flip)
            records = list(getattr(loader.dataset, "records", []))
            metrics = compute_metrics(y_true, y_pred, num_classes=7)
            matrix = _cm(y_true, y_pred)
            arr = np.asarray(matrix)
            block: dict[str, Any] = {
                "num_samples": len(y_true), "accuracy": float(metrics["accuracy"]),
                "macro_precision": float(metrics["macro_precision"]), "macro_recall": float(metrics["macro_recall"]),
                "macro_f1": float(metrics["macro_f1"]), "per_class_f1": metrics["per_class_f1"],
                "per_class_recall": [float(arr[i, i] / arr[i].sum()) if arr[i].sum() else 0.0 for i in range(7)],
                "per_class_precision": [float(arr[i, i] / arr[:, i].sum()) if arr[:, i].sum() else 0.0 for i in range(7)],
                "support": metrics["support"], "confusion_matrix_rows_true_cols_pred": matrix,
            }
            if branch == "face":
                block["by_crop_mode"] = _breakdown(y_true, y_pred, [r.get("crop_mode", "?") for r in records])
            if branch == "audio" and split == "test":
                def spk(r):
                    s = str(r.get("source_path", ""))
                    return "OAF" if "OAF" in s else ("YAF" if "YAF" in s else "unknown")
                block["by_speaker"] = _breakdown(y_true, y_pred, [spk(r) for r in records])
            results["branches"][branch][split] = block
            out_png = out_dir / f"confusion_{branch}_{split}.png"
            _plot(matrix, f"{branch.upper()} — {split} (epoch {info['epoch']}, dùng độ lệch logit đã chốt trên validation)\n"
                          f"acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} n={len(y_true)}", out_png)
            print(f"[{branch}/{split}] acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} -> {out_png}", flush=True)
            print("  recall từng lớp:", {EMOTIONS[i]: round(block['per_class_recall'][i], 4) for i in range(7)}, flush=True)
    out_file = out_dir / "confusion_results.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Đã lưu {out_file}", flush=True)


if __name__ == "__main__":
    main()
