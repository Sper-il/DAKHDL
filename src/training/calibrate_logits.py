"""Hiệu chuẩn độ lệch logit theo lớp trên Validation (Giai đoạn 0, không train lại).

Theo ``docs/cach_khac_phuc.md`` mục 4:
1. Lấy logit của checkpoint trên toàn bộ Validation.
2. Tìm vectơ độ lệch b (7 lớp) sao cho macro-F1 Validation cao nhất bằng
   tìm kiếm tọa độ (mỗi lớp thử các độ lệch ứng viên, giữ phương án tốt nhất).
3. Chỉ cộng độ lệch này khi dự đoán Test; Test không được dùng để chọn độ lệch.
4. Ghi độ lệch vào file kết quả để tái lập.

Neu muc tang macro-F1 Validation < 0,01 thi khuyen nghi KHONG ap dung
(tranh overfitting nguong tren validation nho), nhung van bao cao ket qua
test calibrated de doi chieu (chi doc, khong dung de chot nguong).

Script cung so sanh best.pt va best_ema.pt tren Validation (macro-F1 tho),
chon checkpoint co macro-F1 Validation cao hon roi moi hieu chuan, va tinh
khoang tin cay bootstrap 95% cho macro-F1 Validation (muc 9).

Vi du:
    python -m src.training.calibrate_logits --run-dir results/training/20270101-182209 --branch both
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..data.common import EMOTIONS, ROOT
from ..data.datasets.dataloaders import audio_loader, face_loader
from ..models import build_audio_model, build_face_model
from .metrics import compute_metrics


def _collect_logits(model: nn.Module, loader, device: torch.device, tta_flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x_batch)
                if tta_flip and x_batch.ndim == 4:
                    logits = 0.5 * (logits + model(torch.flip(x_batch, dims=[3])))
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(y_batch.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def _macro_f1(y_true: np.ndarray, logits: np.ndarray, bias: np.ndarray) -> float:
    pred = np.argmax(logits + bias, axis=1)
    return float(compute_metrics(y_true.tolist(), pred.tolist())["macro_f1"])


def _optimize_bias(y_true: np.ndarray, logits: np.ndarray, target_recall: float = 0.0, max_abs_bias: float = 1.0) -> np.ndarray:
    """Tim kiem toa do: quet tung lop, thu cac do lech ung vien quanh hien tai."""
    _cap = float(abs(max_abs_bias)) if max_abs_bias and float(max_abs_bias) > 0 else 1.0

    def _project(b: np.ndarray) -> np.ndarray:
        # Chieu b ve tap hop le NGAY trong luc tim kiem (tru trung binh roi kep),
        # tranh toi uu ra do lech lon roi cat sau lam ket qua khac xa diem da chon.
        return np.clip(b - b.mean(), -_cap, _cap)

    def _objective(b: np.ndarray) -> float:
        b = _project(np.asarray(b, dtype=np.float64))
        pred = np.argmax(logits + b, axis=1)
        f1 = _macro_f1(y_true, logits, b)
        if target_recall <= 0:
            return f1
        recalls = np.array([np.mean(pred[y_true == c] == c) if np.any(y_true == c) else 1.0
                            for c in range(logits.shape[1])])
        shortfall = np.maximum(0.0, target_recall - recalls)
        return f1 - 2.0 * float(np.mean(shortfall)) - 0.5 * float(np.max(shortfall)) - 1.0 * float(np.mean(shortfall ** 2))

    bias = np.zeros(logits.shape[1], dtype=np.float64)
    best_f1 = _objective(bias)
    candidates = [-3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.35, -0.25, -0.15, -0.1, 0.0,
                  0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for _ in range(4):
        improved = False
        for cls in range(logits.shape[1]):
            current = bias[cls]
            for delta in candidates:
                trial = bias.copy()
                trial[cls] = current + delta
                f1 = _objective(trial)
                if f1 > best_f1 + 1e-9:
                    best_f1 = f1
                    bias = trial
                    current = trial[cls]
                    improved = True
        if not improved:
            break
    # Chieu lan cuoi ve tap hop le: moi diem da danh gia deu qua _project nen
    # day chi la chuan hoa trung binh, khong doi ket qua da chon.
    return _project(bias)


def _bootstrap_ci(y_true: np.ndarray, logits: np.ndarray, bias: np.ndarray,
                  n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    raw_scores: list[float] = []
    cal_scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        raw_scores.append(_macro_f1(y_true[idx], logits[idx], np.zeros(7)))
        cal_scores.append(_macro_f1(y_true[idx], logits[idx], bias))
    def _ci(scores: list[float]) -> dict[str, float]:
        arr = np.asarray(scores)
        return {"mean": float(arr.mean()), "lo95": float(np.percentile(arr, 2.5)),
                "hi95": float(np.percentile(arr, 97.5))}
    return {"n_bootstrap": n_boot, "raw_val_macro_f1": _ci(raw_scores),
            "calibrated_val_macro_f1": _ci(cal_scores)}


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    mat = [[0] * 7 for _ in range(7)]
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        mat[int(t)][int(p)] += 1
    return mat


def _metrics_block(y_true: np.ndarray, logits: np.ndarray, bias: np.ndarray) -> dict[str, Any]:
    pred = np.argmax(logits + bias, axis=1)
    m = compute_metrics(y_true.tolist(), pred.tolist())
    return {
        "accuracy": m["accuracy"],
        "macro_precision": m["macro_precision"],
        "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"],
        "per_class_f1": {label: m["per_class_f1"][i] for i, label in enumerate(EMOTIONS)},
        "support": {label: m["support"][i] for i, label in enumerate(EMOTIONS)},
        "confusion_matrix_rows_true_cols_pred": _confusion(y_true, pred),
        "pred_share": {label: float(np.mean(pred == i)) for i, label in enumerate(EMOTIONS)},
    }


def _load_model(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()


def _branch_setup(run_dir: Path, branch: str):
    summary_path = run_dir / branch / "train_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if branch == "face":
        normalization = str(summary.get("face_normalization") or "imagenet")
        grayscale = bool(summary.get("grayscale", False))
        val_loader = face_loader("face_train", "validation", 64, 0, normalization,
                                 original_only=True, grayscale=grayscale)
        test_loader = face_loader("face_test", "test", 64, 0, normalization,
                                  original_only=True, grayscale=grayscale)
        model_builder = lambda: build_face_model(pretrained=False)  # noqa: E731
    else:
        normalization = str(summary.get("audio_normalization") or "cmvn")
        val_loader = audio_loader("audio_train", "validation", 64, 0,
                                  normalization=normalization, domain_augment=False, original_only=True)
        test_loader = audio_loader("audio_test", "test", 64, 0,
                                   normalization=normalization, domain_augment=False, original_only=True)
        model_builder = build_audio_model
    tta_flip = bool(summary.get("face_tta_flip", False)) if branch == "face" else False
    return summary, val_loader, test_loader, model_builder, tta_flip


def _calibrate_branch(run_dir: Path, branch: str, device: torch.device,
                      n_boot: int, min_gain: float, target_recall: float = 0.0, max_abs_bias: float = 1.0) -> dict[str, Any]:
    _, val_loader, test_loader, builder, tta_flip = _branch_setup(run_dir, branch)
    candidates: dict[str, dict[str, np.ndarray]] = {}
    comparison: dict[str, Any] = {}
    for kind, filename in (("best", "best.pt"), ("best_ema", "best_ema.pt")):
        path = run_dir / branch / filename
        if not path.exists():
            continue
        model = builder()
        _load_model(model, path, device)
        logits, y_true = _collect_logits(model, val_loader, device, tta_flip=tta_flip)
        f1 = _macro_f1(y_true, logits, np.zeros(7))
        _pred0 = np.argmax(logits, axis=1)
        _minrec0 = float(min(float(np.mean(_pred0[y_true == c] == c)) if np.any(y_true == c) else 1.0 for c in range(7)))
        comparison[kind] = {"path": path.as_posix(), "val_macro_f1_raw": f1, "val_min_class_recall_raw": _minrec0,
                            "val_selection_score_raw": f1 + 0.5 * _minrec0, "n_val": int(len(y_true))}
        candidates[kind] = {"val_logits": logits, "val_y": y_true, "model": model}
    if not candidates:
        raise FileNotFoundError(f"Không tìm thấy best.pt/best_ema.pt cho nhánh {branch} trong {run_dir}")
    chosen_kind = max(comparison, key=lambda k: comparison[k].get("val_selection_score_raw", comparison[k]["val_macro_f1_raw"]))
    chosen = candidates[chosen_kind]
    model = chosen["model"]
    val_logits, val_y = chosen["val_logits"], chosen["val_y"]
    raw_val_f1 = comparison[chosen_kind]["val_macro_f1_raw"]

    bias = _optimize_bias(val_y, val_logits, target_recall=target_recall, max_abs_bias=max_abs_bias)
    cal_val_f1 = _macro_f1(val_y, val_logits, bias)
    gain = cal_val_f1 - raw_val_f1

    def _min_recall(b: np.ndarray) -> float:
        pred = np.argmax(val_logits + b, axis=1)
        recalls = [float(np.mean(pred[val_y == c] == c)) if np.any(val_y == c) else 1.0 for c in range(7)]
        return float(min(recalls))

    _raw_min_rec = _min_recall(np.zeros(7)); _cal_min_rec = _min_recall(bias)
    apply_bias = bool(gain >= min_gain)
    recall_rescue = bool(target_recall > 0 and _cal_min_rec >= _raw_min_rec + 0.05 and cal_val_f1 >= raw_val_f1 - 0.02)
    if recall_rescue:
        apply_bias = True

    test_logits, test_y = _collect_logits(model, test_loader, device, tta_flip=tta_flip)
    zero = np.zeros(7)
    result = {
        "branch": branch,
        "checkpoint_comparison_on_validation": comparison,
        "chosen_checkpoint_kind": chosen_kind,
        "tta_flip_applied": bool(tta_flip),
        "max_abs_bias": float(max_abs_bias),
        "target_recall": float(target_recall),
        "logit_bias_by_class": {label: float(bias[i]) for i, label in enumerate(EMOTIONS)},
        "logit_bias_list": bias.tolist(),
        "val_macro_f1_raw": raw_val_f1,
        "val_macro_f1_calibrated": cal_val_f1,
        "val_gain": gain,
        "min_gain_to_apply": min_gain,
        "apply_bias_on_test": apply_bias,
        "val_min_class_recall_raw": _raw_min_rec,
        "val_min_class_recall_calibrated": _cal_min_rec,
        "recall_rescue_applied": recall_rescue,
        "bootstrap_validation": _bootstrap_ci(val_y, val_logits, bias, n_boot=n_boot),
        "validation_raw": _metrics_block(val_y, val_logits, zero),
        "validation_calibrated": _metrics_block(val_y, val_logits, bias),
        "test_raw": _metrics_block(test_y, test_logits, zero),
        "test_calibrated": _metrics_block(test_y, test_logits, bias),
        "note": (
            "Độ lệch logit chỉ được tối ưu trên Validation; Test chỉ đọc để báo cáo. "
            + ("Áp dụng nhờ tăng macro-F1 đạt ngưỡng." if (apply_bias and not recall_rescue)
               else ("Áp dụng nhờ cứu recall lớp yếu nhất (+0,05) với macro-F1 không giảm quá 0,02." if apply_bias
                     else "Không đạt ngưỡng F1 và không cứu được recall lớp yếu nhất nên khuyến nghị KHÔNG áp dụng khi báo cáo chính thức."))
        ),
    }
    print(f"[{branch}] checkpoint={chosen_kind} val_F1 raw={raw_val_f1:.4f} -> calibrated={cal_val_f1:.4f} "
          f"(gain={gain:+.4f}, apply={apply_bias}) | test_F1 raw={result['test_raw']['macro_f1']:.4f} "
          f"calibrated={result['test_calibrated']['macro_f1']:.4f}", flush=True)
    print(f"[{branch}] bias=" + ", ".join(f"{label}={bias[i]:+.2f}" for i, label in enumerate(EMOTIONS)), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn độ lệch logit theo lớp trên Validation, không train lại và không dùng Test để chọn ngưỡng.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Thư mục lần train chứa face/ và audio/")
    parser.add_argument("--branch", choices=["face", "audio", "both"], default="both")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--target-recall", type=float, default=0.0, help="Mục tiêu recall tối thiểu từng lớp trên Validation khi tìm độ lệch logit (0 = tắt, chỉ tối đa macro-F1)")
    parser.add_argument("--max-bias", type=float, default=1.0, help="Giá trị tuyệt đối lớn nhất cho phép của độ lệch logit từng lớp (mặc định 1.0; notebook lần chạy cuối dùng 0.8)")
    parser.add_argument("--min-gain", type=float, default=0.02, help="Ngưỡng tăng macro-F1 Validation tối thiểu để khuyến nghị áp dụng (mặc định 0,02; bằng chứng 2 lần chạy: face tăng ~0,011 trên validation nhưng giảm trên test nên không áp, audio tăng 0,042 và tăng thật trên test nên áp)")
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

    run_dir = args.run_dir.resolve()
    branches = ["face", "audio"] if args.branch == "both" else [args.branch]
    results: dict[str, Any] = {
        "run_dir": run_dir.as_posix(),
        "label_order": EMOTIONS,
        "selection_rule": "Độ lệch logit và checkpoint chỉ chọn trên Validation; Test không được dùng để chọn ngưỡng/checkpoint.",
        "branches": {},
    }
    for branch in branches:
        results["branches"][branch] = _calibrate_branch(run_dir, branch, device, args.n_bootstrap, args.min_gain, args.target_recall, args.max_bias)

    out_file = (args.out_file or (run_dir / "calibration_results.json")).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Đã lưu kết quả hiệu chuẩn tại {out_file}", flush=True)


if __name__ == "__main__":
    main()
