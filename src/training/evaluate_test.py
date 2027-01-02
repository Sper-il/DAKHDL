"""Đánh giá checkpoint đã chốt trên tập Test (Bước 7).

Chỉ nạp ``best.pt`` của từng nhánh (checkpoint đã chọn trên Validation).
Không dùng Test để chọn checkpoint, chọn trọng số fusion hay tinh chỉnh
tham số. Hai tập ``face_test`` và ``audio_test`` độc lập nên script chỉ
báo cáo riêng từng nhánh, không tạo dự đoán fusion từ các mẫu không ghép cặp.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..data.common import EMOTIONS, ROOT
from ..data.datasets.dataloaders import audio_loader, face_loader
from ..models import build_audio_model, build_face_model
from .metrics import compute_metrics
from .trainer import evaluate_loader


def _confusion_matrix(y_true: list[int], y_pred: list[int], num_classes: int = 7) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth)][int(pred)] += 1
    return matrix


def _load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint thiếu model_state_dict: {checkpoint_path}")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return {
        "path": checkpoint_path.as_posix(),
        "epoch": checkpoint.get("epoch"),
        "checkpoint_kind": checkpoint.get("checkpoint_kind"),
        "validation_macro_f1": checkpoint.get("val_macro_f1"),
        "validation_macro_f1_smooth": checkpoint.get("val_macro_f1_smooth"),
        "selection_score": checkpoint.get("selection_score"),
    }


def _summarize_branch(
    *,
    branch: str,
    model: nn.Module,
    loader,
    checkpoint_path: Path,
    device: torch.device,
    tta_flip: bool = False,
) -> dict[str, Any]:
    checkpoint_info = _load_checkpoint(model, checkpoint_path, device)
    checkpoint_info["tta_flip_applied"] = bool(tta_flip)
    result = evaluate_loader(model, loader, nn.CrossEntropyLoss(), device, tta_flip=tta_flip)
    y_true = [int(v) for v in result.pop("y_true")]
    y_pred = [int(v) for v in result.pop("y_pred")]
    metrics = compute_metrics(y_true, y_pred, num_classes=len(EMOTIONS))
    per_class = {
        label: {
            "f1": metrics["per_class_f1"][idx],
            "support": metrics["support"][idx],
        }
        for idx, label in enumerate(EMOTIONS)
    }
    return {
        "branch": branch,
        "checkpoint": checkpoint_info,
        "num_samples": len(y_true),
        "loss": float(result["loss"]),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_class_f1": metrics["per_class_f1"],
        "per_class": per_class,
        "support": metrics["support"],
        "confusion_matrix_rows_true_cols_pred": _confusion_matrix(y_true, y_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá best.pt trên tập Test, không chọn checkpoint bằng Test.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Thư mục lần train chứa face/ và audio/")
    parser.add_argument("--branch", choices=["face", "audio", "both"], default="both")
    parser.add_argument("--face-checkpoint", type=Path, default=None)
    parser.add_argument("--audio-checkpoint", type=Path, default=None)
    parser.add_argument("--face-batch-size", type=int, default=64)
    parser.add_argument("--audio-batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out-file", type=Path, default=None)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Đã chọn --device cuda nhưng máy không có GPU/CUDA khả dụng.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 4)))

    branches = ["face", "audio"] if args.branch == "both" else [args.branch]
    run_dir = args.run_dir.resolve()
    face_summary_path = run_dir / "face" / "train_summary.json"
    face_normalization = "imagenet"
    face_grayscale = False
    face_tta_flip = False
    validation_reference: dict[str, Any] = {}
    if face_summary_path.exists():
        face_summary = json.loads(face_summary_path.read_text(encoding="utf-8"))
        face_normalization = str(face_summary.get("face_normalization") or "imagenet")
        if face_summary.get("face_normalization") is None:
            # train_summary.json theo nhánh không lưu face_normalization (chỉ lưu ở
            # train_summary.json gốc), nên đọc bổ sung từ file gốc nếu có.
            root_summary = run_dir / "train_summary.json"
            if root_summary.exists():
                root = json.loads(root_summary.read_text(encoding="utf-8"))
                face_normalization = str(
                    root.get("summaries", {}).get("face", {}).get("face_normalization")
                    or face_normalization
                )
        face_grayscale = bool(face_summary.get("grayscale", False))
        face_tta_flip = bool(face_summary.get("face_tta_flip", face_summary.get("tta_flip", False)))
        validation_reference["face"] = {
            "best_epoch": face_summary.get("best_epoch"),
            "best_checkpoint_kind": face_summary.get("best_checkpoint_kind"),
            "best_val_macro_f1": face_summary.get("best_val_macro_f1"),
            "best_val_accuracy": face_summary.get("best_val_accuracy"),
            "face_grayscale": face_grayscale,
            "face_augment_profile": face_summary.get("face_augment_profile"),
            "label_smoothing": face_summary.get("label_smoothing"),
            "class_max_repeat": face_summary.get("class_max_repeat"),
        }
    audio_summary_path = run_dir / "audio" / "train_summary.json"
    audio_normalization = "dataset"
    if audio_summary_path.exists():
        audio_summary = json.loads(audio_summary_path.read_text(encoding="utf-8"))
        audio_normalization = str(audio_summary.get("audio_normalization") or "dataset")
        if audio_summary.get("audio_normalization") is None:
            root_summary = run_dir / "train_summary.json"
            if root_summary.exists():
                root = json.loads(root_summary.read_text(encoding="utf-8"))
                audio_normalization = str(
                    root.get("summaries", {}).get("audio", {}).get("audio_normalization")
                    or audio_normalization
                )
            validation_reference["audio"] = {
            "best_epoch": audio_summary.get("best_epoch"),
            "best_checkpoint_kind": audio_summary.get("best_checkpoint_kind"),
            "best_val_macro_f1": audio_summary.get("best_val_macro_f1"),
            "best_val_accuracy": audio_summary.get("best_val_accuracy"),
            "audio_normalization": audio_normalization,
            "domain_level": audio_summary.get("domain_level"),
            "label_smoothing": audio_summary.get("label_smoothing"),
            "class_max_repeat": audio_summary.get("class_max_repeat"),
        }

    results: dict[str, Any] = {
        "run_dir": run_dir.as_posix(),
        "device": str(device),
        "label_order": EMOTIONS,
        "selection_rule": "Chỉ dùng best.pt đã chọn trên Validation; Test không được dùng để chọn checkpoint.",
        "validation_reference": validation_reference,
        "branches": {},
    }

    if "face" in branches:
        checkpoint = args.face_checkpoint or (run_dir / "face" / "best.pt")
        loader = face_loader(
            "face_test",
            "test",
            args.face_batch_size,
            num_workers=0,
            normalization=face_normalization,
            original_only=True,
            grayscale=face_grayscale,
        )
        model = build_face_model(pretrained=False)
        summary = _summarize_branch(
            branch="face",
            model=model,
            loader=loader,
            checkpoint_path=checkpoint,
            device=device,
            tta_flip=face_tta_flip,
        )
        results["branches"]["face"] = summary
        print(
            f"[face/test] n={summary['num_samples']} loss={summary['loss']:.6f} "
            f"accuracy={summary['accuracy']:.6f} macro_f1={summary['macro_f1']:.6f} "
            f"epoch={summary['checkpoint']['epoch']} kind={summary['checkpoint']['checkpoint_kind']}",
            flush=True,
        )

    if "audio" in branches:
        checkpoint = args.audio_checkpoint or (run_dir / "audio" / "best.pt")
        loader = audio_loader(
            "audio_test",
            "test",
            args.audio_batch_size,
            num_workers=0,
            normalization=audio_normalization,
            domain_augment=False,
            original_only=True,
        )
        model = build_audio_model()
        summary = _summarize_branch(
            branch="audio",
            model=model,
            loader=loader,
            checkpoint_path=checkpoint,
            device=device,
        )
        results["branches"]["audio"] = summary
        print(
            f"[audio/test] n={summary['num_samples']} loss={summary['loss']:.6f} "
            f"accuracy={summary['accuracy']:.6f} macro_f1={summary['macro_f1']:.6f} "
            f"epoch={summary['checkpoint']['epoch']} kind={summary['checkpoint']['checkpoint_kind']}",
            flush=True,
        )

    out_file = (args.out_file or (run_dir / "test_results.json")).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Đã lưu kết quả Test tại {out_file}", flush=True)


if __name__ == "__main__":
    main()
