"""CLI bước EVAL — `python -m src.evaluation`.

Đọc checkpoint mặt + tiếng -> chạy trên test -> ghi `metrics.json` (3 nhánh).

```bash
python -m src.evaluation \
  --face-ckpt runs/face_resnet18_20261117_062124/best.pt \
  --face-test-csv data/data/splits/face_test.csv \
  --audio-ckpt runs/audio_cnn_20261117_063812/best.pt \
  --audio-test-csv data/data/splits/audio_test_proc.csv \
  --data-root . \
  --run-dir results/runs/<ts>
```

Nguyên tắc:
  - `num_classes` suy từ shape checkpoint — KHÔNG hardcode 7/10.
  - Ngưỡng đạt đọc từ `configs/eval_config.yaml` — KHÔNG hardcode.
  - Trọng số fusion `w_face` chọn trên tập **VAL** (nếu có) — không tune trên test.
  - Mọi con số truy được về 1 file output cụ thể.
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from ..data.labels import class_names, class_names_vi
from ..models.fusion import FUSION_METHODS, fuse_probs
from ..training.trainer_legacy import pick_device
from .data import (build_branch_model, build_pair_loader, infer_num_classes,
                   load_branch_data, load_ckpt, make_pairs, predict_probs,
                   _split_csv)
from .metrics import (collect_pair_probs, evaluate_branch, evaluate_by_source,
                       evaluate_fusion_weights, measure_latency, summarize_probs)

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EVAL_CONFIG = REPO_ROOT / "configs" / "eval_config.yaml"

# Ghi chú khoa học bắt buộc — ghép cặp mặt/tiếng là GHÉP GIẢ LẬP.
PAIRING_NOTE = (
    "LƯU Ý HẠN CHẾ KHOA HỌC: Ảnh mặt và âm thanh đến từ các bộ dữ liệu gốc ĐỘC LẬP "
    "(FER2013+extra vs RAVDESS/CREMA-D/ASVP-ESD), KHÔNG phải cùng một người. "
    "Cặp đánh giá fusion được GHÉP NGẪU NHIÊN theo cùng nhãn cảm xúc (seed cố định). "
    "Vì vậy lỗi của 2 nhánh mang tính thống kê độc lập, lợi ích của Late Fusion đo được "
    "ở đây có xu hướng CAO HƠN so với kịch bản ngoài đời thực (cùng một người, lỗi thường "
    "tương quan). Báo cáo PHẢI nêu rõ điều này."
)


# ----------------------------------------------------------------- tiện ích
def log(msg: str) -> None:
    print(f"[eval] {msg}", flush=True)


def git_rev() -> str | None:
    """`git rev-parse HEAD` để truy vết checkpoint (không bắt buộc)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT),
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def load_eval_config(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy eval config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_csv(explicit, splits_dir, branch: str, split: str) -> Path:
    """CSV ưu tiên: tham số CLI -> <splits_dir>/face_<split>.csv | audio_<split>_proc.csv."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy CSV: {p}")
        return p
    name = f"face_{split}.csv" if branch == "face" else f"audio_{split}_proc.csv"
    p = Path(splits_dir) / name
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy {p} (truyền --{branch}-test-csv nếu khác tên).")
    return p


def load_model(branch: str, ckpt_path: str, device: str,
               variant: str | None = None, num_classes: int | None = None):
    """Dựng model + nạp trọng số từ checkpoint (state_dict thuần hoặc dict có `model`).

    Số lớp được **suy từ shape checkpoint** (không hardcode 7/10) — nếu không
    truyền `num_classes`, hàm thử dựng với các giá trị khả dĩ cho tới khi
    `load_state_dict` khớp.
    """
    from ..models.architecture import build_model

    mc = {}
    cfg_file = REPO_ROOT / "configs" / "model_config.yaml"
    if cfg_file.is_file():
        mc = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    cfg = mc.get(branch, {}) or {}
    variant = variant or cfg.get("variant")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if num_classes is None:
        num_classes = infer_num_classes(state)

    model = build_model(branch, variant=variant, num_classes=num_classes,
                        pretrained=False,
                        dropout=cfg.get("dropout", 0.3),
                        input_size=int(cfg.get("input_size", 48)),
                        wav2vec2_cfg=cfg.get("wav2vec2"))
    model.load_state_dict(state)
    log(f"load {branch}: variant={variant} num_classes={num_classes}")
    return model.to(device).eval()


def plot_confusion(cm, path, title: str = "Ma trận nhầm lẫn") -> Path:
    """Vẽ ma trận nhầm lẫn ra file PNG (matplotlib, không cần seaborn)."""
    from .visualize import plot_confusion_matrix

    return plot_confusion_matrix(cm, output_path=Path(path), title=title,
                                 normalize=False)


def _source_breakdown(branch, split, splits_dir, y_true, y_pred, num_classes,
                      csv_path=None):
    """Breakdown theo nguồn dữ liệu — chỉ có ở nhánh tiếng (CSV có cột `source`)."""
    if branch != "audio":
        return None
    try:
        csv = Path(csv_path) if csv_path else _split_csv(splits_dir, "audio", split)
    except FileNotFoundError:
        return None
    try:
        import pandas as pd
        df = pd.read_csv(csv)
    except Exception as e:  # noqa: BLE001
        log(f"Không đọc được breakdown theo nguồn: {e}")
        return None
    if "source" not in df.columns:
        return None
    label_col = "label" if "label" in df.columns else "emotion"
    src = df["source"].astype(str).to_numpy()
    labels_col = df[label_col].to_numpy(dtype=np.int64)
    src = src[labels_col < num_classes]  # lọc theo thang lớp của model
    if len(src) != len(y_true):
        log(f"Warning: độ dài source ({len(src)}) != số mẫu ({len(y_true)}) — bỏ breakdown.")
        return None
    return evaluate_by_source(y_true, y_pred, src, num_classes)


# ----------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.evaluation", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-config", default=str(DEFAULT_EVAL_CONFIG),
                    help="file YAML chứa ngưỡng đạt (mặc định configs/eval_config.yaml)")
    ap.add_argument("--face-ckpt", help="checkpoint nhánh mặt (best.pt)")
    ap.add_argument("--audio-ckpt", help="checkpoint nhánh tiếng (best.pt)")
    ap.add_argument("--face-test-csv", help="CSV test của nhánh mặt")
    ap.add_argument("--audio-test-csv", help="CSV test của nhánh tiếng")
    ap.add_argument("--face-val-csv", help="CSV val của nhánh mặt (dùng chọn w_face)")
    ap.add_argument("--audio-val-csv", help="CSV val của nhánh tiếng (dùng chọn w_face)")
    ap.add_argument("--data-root", default=".",
                    help="thư mục chứa 'data/' (dùng cho mel_path của nhánh tiếng)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="split đánh giá (mặc định test)")
    ap.add_argument("--run-dir", help="thư mục ghi kết quả (mặc định results/runs/<ts>)")
    ap.add_argument("--w-face", type=float, default=None,
                    help="trọng số nhánh mặt khi fusion; bỏ trống = chọn tối ưu trên val")
    ap.add_argument("--method", choices=list(FUSION_METHODS), default=None,
                    help="cơ chế fusion: arithmetic | geometric")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed ghép cặp (mặc định lấy từ eval_config)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if not args.face_ckpt and not args.audio_ckpt:
        log("Cần ít nhất --face-ckpt hoặc --audio-ckpt.")
        return 2

    eval_cfg = load_eval_config(args.eval_config)
    targets = eval_cfg.get("targets", {}) or {}
    fusion_cfg = eval_cfg.get("fusion", {}) or {}
    pairing_cfg = eval_cfg.get("pairing", {}) or {}
    min_gain = eval_cfg.get("min_gain_over_best_branch")

    method = args.method or fusion_cfg.get("method", "geometric")
    seed = int(args.seed if args.seed is not None else pairing_cfg.get("seed", 42))
    w_grid = [float(w) for w in (fusion_cfg.get("w_face_grid")
                                 or [round(x / 10, 1) for x in range(11)])]

    device = pick_device(args.device)
    use_amp = device.type == "cuda"
    log(f"Thiết bị: {device} | AMP: {use_amp} | method: {method}")

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.run_dir) if args.run_dir else Path("results") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"Thư mục kết quả: {run_dir}")

    out = {
        "time": run_id,
        "run_dir": str(run_dir),
        "git_commit": git_rev(),
        "split": args.split,
        "device": str(device),
        "fusion_method": method,
        "pairing_seed": seed,
        "branches": {},
    }

    # ---------------------------------------------------------- load checkpoint
    face_ck = load_ckpt(args.face_ckpt, "cpu") if args.face_ckpt else None
    audio_ck = load_ckpt(args.audio_ckpt, "cpu") if args.audio_ckpt else None

    face_n = infer_num_classes(face_ck) if face_ck else None
    audio_n = infer_num_classes(audio_ck) if audio_ck else None
    if face_ck and audio_ck and face_n != audio_n:
        raise SystemExit(f"Số lớp khác nhau: mặt {face_n}, tiếng {audio_n}. "
                         "Hai nhánh phải dùng chung thang nhãn.")
    num_classes = face_n or audio_n
    names = class_names(num_classes)
    names_vi = class_names_vi(num_classes)
    out["num_classes"] = num_classes
    out["class_names"] = names
    out["class_names_vi"] = names_vi
    log(f"Số lớp: {num_classes} — {names}")

    # ---------------------------------------------------------- đường dẫn split
    face_csv = _resolve_csv(args.face_test_csv, Path("."), "face", args.split) if face_ck else None
    audio_csv = _resolve_csv(args.audio_test_csv, Path("."), "audio", args.split) if audio_ck else None
    splits_dir = face_csv.parent if face_csv else (audio_csv.parent if audio_csv else Path("."))

    data_root = Path(args.data_root)

    # ---------------------------------------------------------- đánh giá từng nhánh
    branch_bl = {}
    for branch, ck, csv_path in (("face", face_ck, face_csv), ("audio", audio_ck, audio_csv)):
        if ck is None:
            continue
        model, n = build_branch_model(branch, ck)
        model.to(device)
        loader, labels, meta, n2 = load_branch_data(
            branch, ck, splits_dir, data_root, split=args.split,
            batch_size=args.batch_size, num_workers=args.num_workers,
            csv_path=csv_path)
        branch_bl[branch] = {"model": model, "loader": loader, "labels": np.asarray(labels),
                             "meta": meta, "n": n2}

        log(f"--- Nhánh {branch}: {len(labels)} mẫu, {n2} lớp")
        res = evaluate_branch(model, loader, device, num_classes=n2,
                              use_amp=use_amp, class_names=names)

        # breakdown theo nguồn (chỉ nhánh tiếng có cột `source`)
        probs, _ = predict_probs(model, loader, device, use_amp)
        y_pred = probs.argmax(axis=1)
        by_source = _source_breakdown(branch, args.split, splits_dir,
                                      np.asarray(labels), y_pred, n2,
                                      csv_path=csv_path)
        if by_source:
            res["by_source"] = by_source
            for g, v in by_source.items():
                log(f"    nguồn {g:<8} n={v['n']:<5} acc={v['accuracy']:.4f} f1={v['f1_macro']:.4f}")

        target = targets.get(f"accuracy_{branch}")
        if target is not None:
            res["target"] = float(target)
            res["passed"] = bool(res["accuracy"] >= float(target))
        res["checkpoint"] = str(Path(args.face_ckpt if branch == "face" else args.audio_ckpt))
        res["num_classes"] = n2
        out["branches"][branch] = res
        log(f"    acc={res['accuracy']:.4f} f1_macro={res['f1_macro']:.4f} "
            f"latency={res['inference_time_ms']:.2f} ms"
            + (f" | target={target} -> {'ĐẠT' if res['passed'] else 'CHƯA ĐẠT'}"
               if target is not None else ""))

    # ---------------------------------------------------------- fusion
    if face_ck and audio_ck:
        out["fusion"] = _eval_fusion(
            branch_bl, device, use_amp, num_classes, names, args, targets,
            w_grid, method, seed, face_ck, audio_ck, splits_dir, data_root, out,
            min_gain, pairing_cfg)
    else:
        log("Bỏ qua fusion (cần cả --face-ckpt và --audio-ckpt).")
        out["fusion"] = {"skipped": True,
                         "reason": "thiếu checkpoint nhánh mặt hoặc nhánh tiếng"}

    # ---------------------------------------------------------- latency e2e
    lat_target = targets.get("e2e_latency_ms")
    if lat_target is not None and out.get("fusion", {}).get("e2e_latency_ms") is not None:
        out["e2e_latency_target_ms"] = float(lat_target)
        out["e2e_latency_ms"] = out["fusion"]["e2e_latency_ms"]
        out["e2e_latency_passed"] = bool(out["e2e_latency_ms"] <= float(lat_target))

    _write_summary(out)

    path = run_dir / "metrics.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    log(f"Đã ghi {path}")
    return 0


def _eval_fusion(branch_bl, device, use_amp, num_classes, names, args, targets,
                 w_grid, method, seed, face_ck, audio_ck, splits_dir, data_root, out,
                 min_gain, pairing_cfg=None):
    """Đánh giá late fusion: chọn w_face trên VAL (nếu có), báo cáo trên TEST."""
    pairing_cfg = pairing_cfg or {}
    face_bl, audio_bl = branch_bl["face"], branch_bl["audio"]

    # ---- 1. ghép cặp TEST (mỗi mẫu mặt ghép 1 mẫu tiếng CÙNG NHÃN, seed cố định)
    y_face = np.asarray(face_bl["labels"], dtype=np.int64)
    y_audio = np.asarray(audio_bl["labels"], dtype=np.int64)
    idx_f, idx_a, skipped = make_pairs(y_face, y_audio, seed=seed)
    log(f"Ghép cặp test: {len(idx_f)} cặp (seed={seed}); lớp bị bỏ qua: "
        f"{sorted(skipped.keys()) if skipped else 'không có'}")

    # ---- 2. chọn w_face trên VAL (KHÔNG dùng test để tune)
    w_face = args.w_face
    w_source = "cli"
    val_curve = None
    if w_face is None:
        val_curve, w_face = _select_w_on_val(
            face_ck, audio_ck, splits_dir, data_root, args, w_grid, method, seed,
            num_classes, names, device, use_amp)
        w_source = "val_optimized"

    # ---- 3. suy luận trên tập cặp TEST
    face_model, audio_model = face_bl["model"], audio_bl["model"]
    face_ds = _face_dataset(face_ck, splits_dir, data_root, args, num_classes)
    audio_ds = _audio_dataset(audio_ck, splits_dir, data_root, args, num_classes)

    pair_loader = build_pair_loader(face_ds, audio_ds, idx_f, idx_a,
                                     batch_size=args.batch_size,
                                     num_workers=args.num_workers)
    pf, pa, y_pair = collect_pair_probs(face_model, audio_model, pair_loader, device, use_amp)

    # đường cong w trên TEST — chỉ để BÁO CÁO, KHÔNG dùng để chọn w
    test_curve = evaluate_fusion_weights(pf, pa, y_pair, w_grid, num_classes, method, names)
    best = max(test_curve, key=lambda r: r["f1_macro"])

    w_face = float(w_face)
    main_res = summarize_probs(fuse_probs(pf, pa, w_face, 1.0 - w_face, method),
                               y_pair, num_classes, names)
    res = {
        "accuracy": main_res["accuracy"],
        "f1_macro": main_res["f1_macro"],
        "confusion_matrix": main_res["confusion_matrix"],
        "loss": main_res["loss"],
        "top2_accuracy": main_res["top2_accuracy"],
        "per_class": main_res["per_class"],
        "inference_time_ms": None,
        "w_face": w_face,
        "w_audio": 1.0 - w_face,
        "method": method,
        "w_source": w_source,
        "n": int(len(y_pair)),
    }

    # ---- latency end-to-end: mặt + tiếng + fusion trên 1 cặp
    try:
        xf0, xa0, _, _ = next(iter(pair_loader))
        xf0, xa0 = xf0[:1].to(device), xa0[:1].to(device)

        def _one():
            with torch.no_grad():
                lf = face_model(xf0)
                la = audio_model(xa0)
                fuse_probs(torch.softmax(lf.float(), dim=1).cpu().numpy(),
                           torch.softmax(la.float(), dim=1).cpu().numpy(),
                           w_face, 1.0 - w_face, method)

        mean_ms, p50, p95 = measure_latency(_one, device)
        res["inference_time_ms"] = mean_ms
        res["e2e_latency_ms"] = mean_ms
        res["latency_p50_ms"] = p50
        res["latency_p95_ms"] = p95
        log(f"Latency end-to-end: {mean_ms:.2f} ms (p50={p50:.2f}, p95={p95:.2f})")
    except StopIteration:
        log("Không lấy được cặp để đo latency.")

    target = targets.get("accuracy_fusion")
    if target is not None:
        res["target"] = float(target)
        res["passed"] = bool(res["accuracy"] >= float(target))

    # ---- điều kiện DoD: fusion hơn nhánh đơn tốt nhất >= min_gain
    best_branch_acc = max((b["accuracy"] for b in out["branches"].values()
                           if b.get("accuracy") is not None), default=None)
    if best_branch_acc is not None:
        res["best_branch_accuracy"] = float(best_branch_acc)
        res["gain_over_best_branch"] = float(res["accuracy"] - best_branch_acc)
        if min_gain is not None:
            res["min_gain_required"] = float(min_gain)
            res["gain_passed"] = bool(res["gain_over_best_branch"] >= float(min_gain))

    # ---- thông tin ghép cặp (bắt buộc để tái tạo được)
    res["pairing"] = {
        "pairing": "random_same_label",
        "n_pairs": int(len(idx_f)),
        "seed": int(seed),
        "strategy": pairing_cfg.get("strategy", "random_same_label"),
    }
    res["skipped_classes"] = {str(k): v for k, v in skipped.items()}
    res["note"] = PAIRING_NOTE
    res["weight_curve"] = [
        {"w_face": r["w_face"], "accuracy": r["accuracy"], "f1_macro": r["f1_macro"]}
        for r in test_curve
    ]
    if val_curve is not None:
        res["val_weight_curve"] = [
            {"w_face": r["w_face"], "accuracy": r["accuracy"], "f1_macro": r["f1_macro"]}
            for r in val_curve
        ]
    res["best_test_w_face_by_f1"] = float(best["w_face"])
    res["best_test_accuracy"] = float(best["accuracy"])
    res["best_test_f1_macro"] = float(best["f1_macro"])

    log(f"--- Fusion ({method}, w_face={w_face}, nguồn={w_source}): "
        f"acc={res['accuracy']:.4f} f1_macro={res['f1_macro']:.4f}"
        + (f" | target={target} -> {'ĐẠT' if res['passed'] else 'CHƯA ĐẠT'}"
           if target is not None else ""))
    return res


# ----------------------------------------------------------------- phụ trợ dataset
def _face_dataset(face_ck, splits_dir, data_root, args, num_classes):
    """Dataset mặt tương ứng với split đang đánh giá (để ghép cặp theo index)."""
    from .data import make_eval_loader
    csv = args.face_test_csv or str(_split_csv(splits_dir, "face", args.split))
    _, _, _, ds = make_eval_loader(
        "face", Path(csv), data_root, num_classes,
        float(face_ck.get("mean", 0.5)), float(face_ck.get("std", 0.5)),
        batch_size=args.batch_size, num_workers=args.num_workers, return_dataset=True)
    return ds


def _audio_dataset(audio_ck, splits_dir, data_root, args, num_classes):
    """Dataset tiếng tương ứng với split đang đánh giá (để ghép cặp theo index)."""
    from .data import make_eval_loader
    csv = args.audio_test_csv or str(_split_csv(splits_dir, "audio", args.split))
    _, _, _, ds = make_eval_loader(
        "audio", Path(csv), data_root, num_classes,
        float(audio_ck.get("mean", 0.0)), float(audio_ck.get("std", 1.0)),
        batch_size=args.batch_size, num_workers=args.num_workers, return_dataset=True)
    return ds


def _select_w_on_val(face_ck, audio_ck, splits_dir, data_root, args, w_grid, method,
                      seed, num_classes, names, device, use_amp):
    """Chọn w_face tối ưu trên tập VAL — tránh rò rỉ test set."""
    from .data import build_pair_loader, make_eval_loader

    face_val_csv = Path(args.face_val_csv) if args.face_val_csv else \
        _split_csv(splits_dir, "face", "val")
    audio_val_csv = Path(args.audio_val_csv) if args.audio_val_csv else \
        _split_csv(splits_dir, "audio", "val")
    if not face_val_csv.is_file() or not audio_val_csv.is_file():
        log(f"Không có CSV val (mặt={face_val_csv.exists()}, tiếng={audio_val_csv.exists()}) "
            "-> dùng w_face=0.5 mặc định.")
        return None, 0.5

    log(f"Chọn w_face trên VAL: {face_val_csv.name} + {audio_val_csv.name}")
    face_model, fn = build_branch_model("face", face_ck)
    audio_model, an = build_branch_model("audio", audio_ck)
    face_model.to(device)
    audio_model.to(device)

    _, y_f, _, face_ds = make_eval_loader(
        "face", face_val_csv, data_root, fn, float(face_ck.get("mean", 0.5)),
        float(face_ck.get("std", 0.5)), batch_size=args.batch_size,
        num_workers=args.num_workers, return_dataset=True)
    _, y_a, _, audio_ds = make_eval_loader(
        "audio", audio_val_csv, data_root, an, float(audio_ck.get("mean", 0.0)),
        float(audio_ck.get("std", 1.0)), batch_size=args.batch_size,
        num_workers=args.num_workers, return_dataset=True)

    idx_f, idx_a, _ = make_pairs(np.asarray(y_f), np.asarray(y_a), seed=seed)
    pair_loader = build_pair_loader(face_ds, audio_ds, idx_f, idx_a,
                                     batch_size=args.batch_size,
                                     num_workers=args.num_workers)
    pf, pa, y = collect_pair_probs(face_model, audio_model, pair_loader, device, use_amp)
    curve = evaluate_fusion_weights(pf, pa, y, w_grid, num_classes, method, names)
    best = max(curve, key=lambda r: r["f1_macro"])
    log(f"    w_face tối ưu trên val = {best['w_face']} "
        f"(val f1_macro={best['f1_macro']:.4f}, val acc={best['accuracy']:.4f})")
    return curve, float(best["w_face"])


def _write_summary(out):
    """In bảng tóm tắt pass/fail ra console."""
    log("=" * 72)
    log(f"{'nhánh':<10}{'accuracy':>12}{'f1_macro':>12}{'target':>10}  kết quả")
    for name, b in out.get("branches", {}).items():
        tgt = b.get("target")
        st = "ĐẠT" if b.get("passed") else ("CHƯA ĐẠT" if tgt is not None else "-")
        log(f"{name:<10}{b.get('accuracy', float('nan')):>12.4f}"
            f"{b.get('f1_macro', float('nan')):>12.4f}"
            f"{(tgt if tgt is not None else float('nan')):>10.2f}  {st}")
    f = out.get("fusion", {})
    if f and not f.get("skipped"):
        tgt = f.get("target")
        st = "ĐẠT" if f.get("passed") else ("CHƯA ĐẠT" if tgt is not None else "-")
        log(f"{'fusion':<10}{f.get('accuracy', float('nan')):>12.4f}"
            f"{f.get('f1_macro', float('nan')):>12.4f}"
            f"{(tgt if tgt is not None else float('nan')):>10.2f}  {st}")
        if "gain_over_best_branch" in f:
            log(f"{'':10}  hơn nhánh đơn tốt nhất: {f['gain_over_best_branch']:+.4f} "
                f"(yêu cầu >= +{f.get('min_gain_required', 0):.2f}) -> "
                f"{'ĐẠT' if f.get('gain_passed') else 'CHƯA ĐẠT'}")
        if out.get("e2e_latency_ms") is not None:
            lat = out.get("e2e_latency_target_ms")
            log(f"{'':10}  latency e2e: {out['e2e_latency_ms']:.2f} ms"
                + (f" (mục tiêu <= {lat:.0f} ms) -> "
                   f"{'ĐẠT' if out.get('e2e_latency_passed') else 'CHƯA ĐẠT'}"
                   if lat is not None else ""))
    log("=" * 72)
    log("LƯU Ý: " + PAIRING_NOTE)


if __name__ == "__main__":
    sys.exit(main())

