"""CLI eval 1 nhanh tren val/test — theo chuan skill `ai-fusion-workflow`.

  - Doc target tu `configs/eval_config.yaml` (khong hardcode).
  - Suy `num_classes` tu shape checkpoint (khong hardcode 10).
  - Ghi `results/runs/<ts>/metrics.json` theo schema:
      { branch, checkpoint, commit, split, metrics: {metric: {value, target, passed}} }
  - Do inference time (model level) + latency end-to-end.
  - Ve confusion matrix vao `plots/`.

Dung:
  python -m src.evaluation --branch face \
      --ckpt models/checkpoints/face/best.pt \
      --val-csv data/splits/face_hq_val.csv \
      --test-csv data/splits/face_hq_test.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ helpers

def git_commit() -> str:
    """Commit hash hien tai (de truy vet checkpoint)."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def infer_num_classes(state: dict) -> int:
    """Suy so lop tu shape cua weight cuoi trong checkpoint.

    KHONG DOAN: thu load checkpoint voi cac gia tri kha nang, gia tri nao
    khop shape thi dung. Cach nay chinh xac cho moi kien truc
    (ResNet/EfficientNet/ViT/Conv-BiLSTM/Wav2Vec2) ma khong can hardcode ten.
    """
    # Lay kich thuoc output cua lop Linear cuoi theo thu tu khai bao trong state
    sizes: list[int] = []
    for k, v in state.items():
        if not hasattr(v, "shape") or len(getattr(v, "shape", ())) != 2:
            continue
        kl = k.lower()
        if any(t in kl for t in ("head", "classifier", "fc.", "output",
                                 "last_linear", "dense", "pre_classifier")):
            sizes.append(int(v.shape[0]))
    # Lay tat ca kich thuoc output cua Linear -> ky vong so lop nam trong do
    for k, v in state.items():
        if hasattr(v, "shape") and len(getattr(v, "shape", ())) == 2:
            sizes.append(int(v.shape[0]))
    # Uu tien cac gia tri nho (so lop class thuong < so hidden)
    cand = sorted(set(sizes))
    return cand[0] if cand else 10


def load_state_with_probe(model_builder, state: dict, device: str,
                          branch: str, variant: str, branch_cfg: dict) -> nn.Module:
    """Dung model + load state, tu do so lop bang cach thu nhieu gia tri.

    Khong hardcode so lop -> tuong thich checkpoint 7 lop cu va 10 lop moi.
    """
    import torch.nn as nn

    def build(n_cls: int):
        return model_builder(branch, variant=variant, num_classes=n_cls,
                             pretrained=False,
                             dropout=branch_cfg.get("dropout", 0.3),
                             wav2vec2_cfg=branch_cfg.get("wav2vec2"))

    # 1) Thu suy nhanh -> do lai bang cach load that
    guess = infer_num_classes(state)
    candidates = [guess] + [c for c in range(2, 51) if c != guess]

    for n_cls in candidates:
        try:
            model = build(n_cls)
            model.load_state_dict(state)
            logger.info(f"load model: variant={variant} num_classes={n_cls} "
                        f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
            return model.to(device).eval()
        except RuntimeError as e:
            if "size mismatch" not in str(e):
                raise
            continue
    raise RuntimeError(f"Khong doan duoc so lop tu checkpoint "
                       f"(gia tri thu: {candidates[:10]}...)")


def load_model(branch: str, ckpt_path: str, device: str,
               variant: str | None = None, num_classes: int | None = None):
    """Dung model + load trong so (state_dict thuan)."""
    import yaml

    from src.models.architecture import build_model

    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    cfg = mc[branch]
    variant = variant or cfg.get("variant")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    if num_classes is not None:
        model = build_model(branch, variant=variant, num_classes=num_classes,
                            pretrained=False,
                            dropout=cfg.get("dropout", 0.3),
                            wav2vec2_cfg=cfg.get("wav2vec2"))
        model.load_state_dict(state)
        logger.info(f"load model: variant={variant} num_classes={num_classes}")
        return model.to(device).eval()

    # Tu do so lop bang cach thu load (khong hardcode)
    return load_state_with_probe(build_model, state, device, branch,
                                 variant, cfg)


def build_loader(branch: str, csv_path: str, variant: str, batch_size: int,
                 num_workers: int):
    """Tao DataLoader val/test (shuffle=False)."""
    import yaml

    from src.data.dataloaders import build_audio_loader, build_face_loader
    from src.data.transforms import build_val_face_transform
    from src.models.architecture import RAW_WAVEFORM_VARIANTS

    if branch == "face":
        return build_face_loader(csv_path, batch_size=batch_size,
                                 shuffle=False, num_workers=num_workers,
                                 transform=build_val_face_transform())

    raw_wav = variant in RAW_WAVEFORM_VARIANTS
    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    wsec = mc["audio"].get("wav2vec2", {}).get("waveform_sec", 1.0)
    return build_audio_loader(csv_path, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers,
                              mode="waveform" if raw_wav else "mel",
                              waveform_sec=wsec)


@torch.no_grad()
def predict(model, loader, device: str, measure_latency: bool = False):
    """Tra (y_true, y_pred, y_prob, stats)."""
    all_pred, all_true, all_prob = [], [], []
    n_batch = 0
    total_infer_s = 0.0

    for batch in loader:
        x = None
        for key in ("image", "mel", "waveform"):
            if key in batch:
                x = batch[key]
                break
        y = batch["label"]
        x = x.to(device, non_blocking=True)

        if measure_latency and device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        if measure_latency and device == "cuda":
            torch.cuda.synchronize()
        total_infer_s += time.perf_counter() - t0

        probs = torch.softmax(logits.float(), dim=-1)
        all_pred += logits.argmax(dim=-1).cpu().tolist()
        all_true += y.tolist()
        all_prob.append(probs.cpu().numpy())
        n_batch += 1

    n_samples = len(all_true)
    stats = {
        "inference_time_ms": (total_infer_s / max(1, n_samples)) * 1000,
        "throughput_per_sec": n_samples / total_infer_s if total_infer_s else 0.0,
        "n_batches": n_batch,
    }
    return np.array(all_true), np.array(all_pred), \
        np.concatenate(all_prob, axis=0), stats


def plot_confusion(cm, path: Path, title: str) -> None:
    """Ve confusion matrix (matplotlib, khong can seaborn)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("thieu matplotlib -> bo qua confusion matrix")
        return
    from src.models.fusion import EMOTIONS

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    n = len(cm)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    labels = EMOTIONS[:n] if n <= len(EMOTIONS) else \
        [f"c{i}" for i in range(n)]
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    th = cm.max() / 2 if cm.max() else 1
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > th else "black", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info(f"confusion matrix -> {path}")


def error_analysis(y_true, y_pred, per_class, top_k: int = 10) -> dict:
    """Top case sai + gom nhom nguyen nhan."""
    wrong = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t != p:
            wrong.append({"idx": int(i), "true": int(t), "pred": int(p)})
    # dem theo cap (true,pred) -> suy nguyen nhan
    pairs: dict[tuple[int, int], int] = {}
    for w in wrong:
        key = (w["true"], w["pred"])
        pairs[key] = pairs.get(key, 0) + 1
    top_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:top_k]
    # lop hiem bi sai nhieu nhat
    per_class_err = []
    for c in per_class:
        if c["support"] > 0:
            per_class_err.append({
                "emotion": c["emotion"],
                "support": c["support"],
                "recall": c["recall"],
                "fn": c["fn"],
            })
    per_class_err.sort(key=lambda e: (e["recall"], -e["fn"]))
    return {
        "n_wrong": len(wrong),
        "worst_samples": wrong[:top_k],
        "top_confusions": [{"true": t, "pred": p, "count": c}
                           for (t, p), c in top_pairs],
        "worst_classes": per_class_err[:5],
    }


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description="Danh gia 1 nhanh tren val/test")
    ap.add_argument("--branch", choices=["face", "audio"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-csv", default=None)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--variant", default=None,
                    help="Ghi de variant trong config (phai khop checkpoint)")
    ap.add_argument("--eval-config", default="configs/eval_config.yaml")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None, help="Ghi metrics ra JSON")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    import yaml

    from src.evaluation.metrics import compute_metrics, format_report

    with open(args.eval_config, encoding="utf-8") as f:
        ec = yaml.safe_load(f)
    with open("configs/data_config.yaml", encoding="utf-8") as f:
        dc = yaml.safe_load(f)
    with open("configs/model_config.yaml", encoding="utf-8") as f:
        mc = yaml.safe_load(f)

    variant = args.variant or mc[args.branch].get("variant")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"device={device} variant={variant} ckpt={args.ckpt}")

    model = load_model(args.branch, args.ckpt, device, variant=variant)
    bs = args.batch_size or dc[args.branch]["batch_size"]
    nw = dc[args.branch].get("num_workers", 4)

    ts = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = Path(args.run_dir) if args.run_dir else \
        Path("results/runs") / f"{ts}_eval_{args.branch}"
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    target_key = f"accuracy_{args.branch}"
    target_acc = ec.get("targets", {}).get(target_key)

    payload = {
        "branch": args.branch,
        "variant": variant,
        "checkpoint": args.ckpt,
        "commit": git_commit(),
        "time": ts,
        "device": device,
        "splits": {},
    }

    for split, csv_path in [("val", args.val_csv), ("test", args.test_csv)]:
        if not csv_path:
            continue
        loader = build_loader(args.branch, csv_path, variant, bs, nw)
        yt, yp, yprob, stats = predict(model, loader, device,
                                       measure_latency=(split == "test"))
        m = compute_metrics(yt, yp)
        m.update(stats)
        print(format_report(f"{args.branch.upper()} - {split.upper()}", m))

        # schema skill: metric -> {value, target, passed}
        acc_target = target_acc
        f1_target = ec.get("targets", {}).get("f1_macro")
        m_block = {
            "accuracy": {"value": m["accuracy"], "target": acc_target,
                         "passed": (m["accuracy"] >= acc_target)
                         if acc_target else None},
            "f1_macro": {"value": m["f1_macro"], "target": f1_target,
                         "passed": (m["f1_macro"] >= f1_target)
                         if f1_target else None},
            "inference_time_ms": {"value": m["inference_time_ms"],
                                  "target": None, "passed": None},
            "throughput_per_sec": {"value": m["throughput_per_sec"],
                                   "target": None, "passed": None},
        }
        payload["splits"][split] = {
            "metrics": m_block,
            "n_samples": m["n_samples"],
            "per_class": m["per_class"],
            "confusion_matrix": m["confusion_matrix"],
            "f1_weighted": m["f1_weighted"],
            "precision_macro": m["precision_macro"],
            "recall_macro": m["recall_macro"],
            "error_analysis": error_analysis(yt, yp, m["per_class"]),
        }
        plot_confusion(m["confusion_matrix"],
                       run_dir / "plots" / f"confusion_{split}.png",
                       f"Confusion matrix — {split.upper()} ({variant})")

    # ghi metrics.json vao run dir (skill convention)
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"metrics.json -> {run_dir / 'metrics.json'}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        logger.info(f"da ghi {out}")

    # in bang pass/fail
    print("\n" + "=" * 62)
    print(f"{'split':<8}{'metric':<16}{'value':>9}{'target':>9}  status")
    print("=" * 62)
    for split, blk in payload["splits"].items():
        for name, v in blk["metrics"].items():
            tgt = v["target"]
            st = "-" if v["passed"] is None else \
                ("PASS" if v["passed"] else "FAIL")
            print(f"{split:<8}{name:<16}{v['value']:>9.4f}"
                  f"{(f'{tgt:.4f}' if tgt else '-'):>9}  {st}")


if __name__ == "__main__":
    main()
