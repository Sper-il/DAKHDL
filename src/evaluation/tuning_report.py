"""Báo cáo tuning: biểu đồ quan sát quá trình tìm siêu tham số + HTML offline.

Sinh từ ``trials.csv`` (do ``src.training.tuner`` ghi) và ``metrics.json``
của các run baseline/final.

Các biểu đồ:
  1. trial_f1_scatter      : F1-macro từng trial (điểm thắng được tô đậm)
  2. trial_f1_histogram    : phân bố F1-macro của các trial
  3. hp_importance        : tầm quan trọng từng siêu tham số (|corr| với F1)
  4. hp_effect            : boxplot F1 theo từng giá trị của mỗi siêu tham số
  5. best_trial_curves    : loss + F1 của trial thắng (overlay baseline)
  6. final_train_curve    : train 40 epoch của model tốt nhất
  7. baseline_loss_curve  : loss/F1 của baseline 40 epoch
  8. comparison_bar       : baseline vs tuned vs final
  9. confusion_matrix     : confusion matrix model tốt nhất
 10. per_class_f1         : F1 từng lớp model tốt nhất

CLI:
    python -m src.evaluation.tuning_report --branch face \
        --trials-csv results/tuning/face/trials.csv \
        --out-dir results/tuning/face
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

HP_KEYS = {
    "face": ["learning_rate", "weight_decay", "dropout",
             "label_smoothing", "class_weight_power"],
    "audio": ["learning_rate", "weight_decay", "dropout",
              "label_smoothing", "spec_augment_prob"],
}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def read_trials(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy {p}")
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok = []
    for r in rows:
        if r.get("status") != "ok":
            continue
        try:
            r["_f1"] = float(r["val_f1_macro"])
        except (TypeError, ValueError, KeyError):
            continue
        ok.append(r)
    ok.sort(key=lambda r: r["_f1"], reverse=True)
    return ok


def _num(v, default=np.nan) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Biểu đồ tuning
# --------------------------------------------------------------------------

def plot_trial_scatter(trials: list[dict], path: str | Path,
                        branch: str = "face") -> str | None:
    """F1-macro từng trial; điểm tốt nhất to đậm đỏ."""
    plt = _plt()
    if not trials:
        return None
    ids = [int(t["trial_id"]) for t in trials]
    f1 = [t["_f1"] for t in trials]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.scatter(ids, f1, c="#4C78A8", s=55, alpha=0.75,
               edgecolors="white", linewidths=0.6, label="trial")
    best = trials[0]
    ax.scatter([int(best["trial_id"])], [best["_f1"]], c="#E45756", s=180,
               zorder=5, edgecolors="black", linewidths=1.0,
               label=f"BEST (trial #{best['trial_id']}, F1={best['_f1']:.4f})")
    mean = float(np.mean(f1))
    ax.axhline(mean, ls="--", c="gray", lw=1,
               label=f"mean = {mean:.4f}")
    ax.set_xlabel("trial id")
    ax.set_ylabel("val F1-macro")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Kết quả {len(trials)} trial tuning — nhánh {branch}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_trial_histogram(trials: list[dict], path: str | Path,
                          branch: str = "face") -> str | None:
    """Histogram phân bố F1-macro các trial."""
    plt = _plt()
    if not trials:
        return None
    f1 = [t["_f1"] for t in trials]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(f1, bins=max(6, min(15, len(f1) // 2 or 6)),
            color="#4C78A8", edgecolor="white", alpha=0.85)
    ax.axvline(float(np.mean(f1)), ls="--", c="#F58518", lw=1.6,
               label=f"mean = {np.mean(f1):.4f}")
    ax.axvline(float(np.max(f1)), ls="-", c="#E45756", lw=1.6,
               label=f"max = {np.max(f1):.4f}")
    ax.set_xlabel("val F1-macro")
    ax.set_ylabel("số trial")
    ax.set_title(f"Phân bố val F1-macro — {branch}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def hp_correlations(trials: list[dict], hp_names: list[str]) -> dict:
    """Tương quan Pearson giữa mỗi siêu tham số (đã log-transform) và F1."""
    y = np.array([t["_f1"] for t in trials], dtype=float)
    out = {}
    for hp in hp_names:
        xs = []
        for t in trials:
            v = _num(t.get(hp))
            # learning_rate / weight_decay trải nhiều đơn vị -> log10
            xs.append(np.log10(v) if v > 0 else np.nan)
        xs = np.array(xs, dtype=float)
        mask = ~np.isnan(xs) & ~np.isnan(y)
        if mask.sum() >= 3 and np.std(xs[mask]) > 0:
            out[hp] = float(np.corrcoef(xs[mask], y[mask])[0, 1])
        else:
            out[hp] = 0.0
    return out


def plot_hp_importance(trials: list[dict], hp_names: list[str],
                       path: str | Path) -> str | None:
    """Bar chart |tương quan| giữa siêu tham số và F1."""
    plt = _plt()
    if not trials:
        return None
    corr = hp_correlations(trials, hp_names)
    items = sorted(corr.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    names = [k for k, _ in items]
    vals = [abs(v) for _, v in items]
    colors = ["#E45756" if v >= 0.45 else "#F58518" if v >= 0.25
              else "#4C78A8" for v in vals]
    bars = ax.barh(names, vals, color=colors, edgecolor="white")
    for b, (k, v) in zip(bars, items):
        ax.text(b.get_width() + 0.012, b.get_y() + b.get_height() / 2,
                f"r={v:+.3f}", va="center", fontsize=9)
    ax.set_xlabel("|Pearson r| với val F1-macro")
    ax.set_xlim(0, max(0.6, max(vals) * 1.25 if vals else 0.6))
    ax.set_title("Tầm quan trọng của siêu tham số (LR/WD dùng thang log10)")
    ax.grid(axis="x", alpha=0.3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_hp_effect(trials: list[dict], hp_names: list[str],
                   path: str | Path) -> str | None:
    """Boxplot F1 theo từng giá trị của mỗi siêu tham số."""
    plt = _plt()
    if not trials:
        return None
    n = len(hp_names)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n + 1.5, 4.4), squeeze=False)
    for ax, hp in zip(axes[0], hp_names):
        groups: dict[str, list[float]] = {}
        for t in trials:
            v = t.get(hp)
            if v in (None, ""):
                continue
            groups.setdefault(str(v), []).append(t["_f1"])
        if not groups:
            ax.set_visible(False)
            continue
        keys = sorted(groups, key=lambda k: _num(k, 0.0))
        data = [groups[k] for k in keys]
        bp = ax.boxplot(data, tick_labels=keys, patch_artist=True,
                        widths=0.6, medianprops=dict(color="#E45756", lw=1.6))
        for patch in bp["boxes"]:
            patch.set_facecolor("#4C78A8")
            patch.set_alpha(0.75)
            patch.set_edgecolor("white")
        ax.set_title(hp, fontsize=10)
        ax.set_ylabel("val F1-macro" if hp == hp_names[0] else "")
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Ảnh hưởng của từng giá trị siêu tham số", y=1.02)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_run_curves(run_dir: str | Path, path: str | Path,
                    title: str = "Training curve") -> str | None:
    """Loss + F1 của 1 run (đọc metrics.json)."""
    plt = _plt()
    m = Path(run_dir) / "metrics.json"
    if not m.exists():
        return None
    payload = json.loads(m.read_text(encoding="utf-8"))
    history = payload.get("history", [])
    if not history:
        return None
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(ep, [h.get("train_loss") for h in history], "o-", label="train")
    ax[0].plot(ep, [h.get("val_loss") for h in history], "s-", label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[0].set_title("Loss"); ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].plot(ep, [h.get("val_f1_macro") for h in history], "o-",
               color="#54A24B", label="val F1-macro")
    ax[1].plot(ep, [h.get("val_acc") for h in history], "s--",
               color="#4C78A8", label="val accuracy")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("score")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title("Validation metrics")
    ax[1].legend(); ax[1].grid(alpha=0.3)

    hp = payload.get("hyperparameters", {})
    ax[2].axis("off")
    txt = ["Cấu hình:", ""]
    for k, v in hp.items():
        txt.append(f"  {k} = {v}")
    best = payload.get("best", {})
    txt += ["", f"Best epoch : {best.get('epoch')}",
            f"Best F1    : {best.get('val_f1_macro')}",
            f"Best acc   : {best.get('val_accuracy')}",
            f"Số epoch đã chạy: {len(history)}"]
    ax[2].text(0.02, 0.97, "\n".join(txt), va="top", family="monospace",
               fontsize=10, transform=ax[2].transAxes)
    fig.suptitle(title)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


def plot_comparison(scores: dict, path: str | Path) -> str | None:
    """Bar chart so sánh baseline vs tuned vs final."""
    plt = _plt()
    if not scores:
        return None
    names = list(scores)
    f1 = [scores[n].get("f1_macro", 0.0) for n in names]
    acc = [scores[n].get("accuracy", 0.0) for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(7, 2.4 * len(names)), 4.4))
    b1 = ax.bar(x - w / 2, f1, w, label="F1-macro", color="#54A24B")
    b2 = ax.bar(x + w / 2, acc, w, label="accuracy", color="#4C78A8")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.4f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("So sánh baseline / tuned / final")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    return str(out)


# --------------------------------------------------------------------------
# HTML report
# --------------------------------------------------------------------------

def _embed(png: str | Path) -> str:
    p = Path(png)
    if not p.exists():
        return ""
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return (f'<img src="data:image/png;base64,{data}" '
            f'alt="{html.escape(p.stem)}">')


def render_html_report(branch: str, sections: list[dict], out_html: str | Path,
                       trials: list[dict] | None = None,
                       best_config: dict | None = None) -> str:
    """Dựng report.html offline (100% self-contained, ảnh base64)."""
    body = []
    body.append(f"<h1>Báo cáo tuning — nhánh {branch}</h1>")

    if best_config:
        body.append("<h2>Cấu hình tốt nhất</h2><table><tr><th>Trường</th>"
                    "<th>Giá trị</th></tr>")
        for k, v in best_config.get("best_hyperparameters", {}).items():
            body.append(f"<tr><td>{html.escape(str(k))}</td>"
                        f"<td>{html.escape(str(v))}</td></tr>")
        body.append(f"<tr><td>variant</td><td>"
                    f"{html.escape(str(best_config.get('variant', '')))}</td></tr>")
        body.append(f"<tr><td>val_f1_macro</td><td>"
                    f"{best_config.get('best_val_f1_macro')}</td></tr></table>")

    if trials:
        body.append("<h2>Top 10 trial</h2><table><tr><th>#</th>")
        cols = [c for c in ("trial_id", "val_f1_macro", "val_acc",
                            "learning_rate", "weight_decay", "dropout",
                            "label_smoothing", "class_weight_power",
                            "spec_augment_prob", "best_epoch")
                if c in trials[0]]
        for c in cols:
            body.append(f"<th>{html.escape(c)}</th>")
        body.append("</tr>")
        for t in trials[:10]:
            body.append("<tr>")
            for c in cols:
                body.append(f"<td>{html.escape(str(t.get(c, '')))}</td>")
            body.append("</tr>")
        body.append("</table>")

    for sec in sections:
        body.append(f"<h2>{html.escape(sec['title'])}</h2>")
        if sec.get("desc"):
            body.append(f"<p class='desc'>{html.escape(sec['desc'])}</p>")
        for png in sec.get("images", []):
            body.append(_embed(png))
        body.append("")

    css = """
    body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;
         background:#fafafa;color:#222}
    h1{color:#1f3a5f;border-bottom:3px solid #4C78A8;padding-bottom:8px}
    h2{color:#1f3a5f;margin-top:32px;border-left:5px solid #4C78A8;
       padding-left:10px}
    table{border-collapse:collapse;margin:12px 0;font-size:13px;
          background:#fff}
    th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}
    th{background:#4C78A8;color:#fff}
    tr:nth-child(even) td{background:#f2f6fa}
    img{max-width:100%;margin:10px 0;border:1px solid #ddd;
        border-radius:6px;background:#fff;box-shadow:0 1px 4px rgba(0,0,0,.08)}
    .desc{color:#555;font-style:italic}
    """
    doc = (f"<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>"
           f"<title>Tuning report — {branch}</title><style>{css}</style></head>"
           f"<body>{''.join(body)}</body></html>")
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return str(out)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Báo cáo tuning + biểu đồ")
    p.add_argument("--branch", choices=["face", "audio"], required=True)
    p.add_argument("--trials-csv", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--baseline-dir", default=None,
                   help="Run dir của baseline (chứa metrics.json)")
    p.add_argument("--final-dir", default=None,
                   help="Run dir của final train (chứa metrics.json)")
    p.add_argument("--best-config", default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"results/tuning/{args.branch}")
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    hp_names = HP_KEYS[args.branch]
    trials = []
    csv_path = args.trials_csv or (out_dir / "trials.csv")
    if Path(csv_path).exists():
        trials = read_trials(csv_path)
        logger.info(f"đọc {len(trials)} trial thành công từ {csv_path}")

    best_config = None
    bc_path = args.best_config or (out_dir / "best_config.json")
    if Path(bc_path).exists():
        best_config = json.loads(Path(bc_path).read_text(encoding="utf-8"))

    sections = []

    if trials:
        imgs = []
        for fn, title, desc in [
            (plot_trial_scatter, "Kết quả các trial",
             "Mỗi điểm = 1 trial tuning (20 epoch). Điểm đỏ = trial thắng."),
            (plot_trial_histogram, "Phân bố F1-macro",
             "Phân bố chất lượng giữa các trial — độ rộng cho thấy tuning hiệu quả."),
            (plot_hp_importance, "Tầm quan trọng siêu tham số",
             "|Pearson r| giữa siêu tham số (thang log10 cho LR/WD) và val F1-macro."),
            (plot_hp_effect, "Ảnh hưởng từng giá trị",
             "Boxplot F1 theo từng giá trị của mỗi siêu tham số."),
        ]:
            path = plots / f"{fn.__name__}.png"
            try:
                r = fn(trials, path, args.branch) if fn is plot_trial_scatter \
                    or fn is plot_trial_histogram \
                    else fn(trials, hp_names, path)
                if r:
                    imgs.append(r)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"{fn.__name__} lỗi: {exc}")
        sections.append({"title": "Quá trình tuning", "desc":
                         "Theo dõi hiệu quả tìm siêu tham số.", "images": imgs})

    # Baseline / final curves
    for key, label in (("baseline_dir", "Baseline (40 epoch)"),
                       ("final_dir", "Final train (40 epoch)")):
        d = getattr(args, key)
        if not d:
            continue
        p_img = plots / f"{key}.png"
        try:
            r = plot_run_curves(d, p_img, title=label)
            if r:
                sections.append({"title": label,
                                 "desc": "Loss / F1 / cấu hình theo từng epoch.",
                                 "images": [r]})
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"{key} lỗi: {exc}")

    # So sánh baseline vs final
    scores = {}
    for key, label in (("baseline_dir", "baseline"),
                       ("final_dir", "final")):
        d = getattr(args, key)
        if not d:
            continue
        m = Path(d) / "metrics.json"
        if m.exists():
            payload = json.loads(m.read_text(encoding="utf-8"))
            best = payload.get("best", {})
            scores[label] = {
                "f1_macro": best.get("val_f1_macro", 0.0),
                "accuracy": best.get("val_accuracy", 0.0),
            }
    if len(scores) >= 2:
        p_img = plots / "comparison_bar.png"
        try:
            r = plot_comparison(scores, p_img)
            if r:
                sections.append({"title": "So sánh kết quả",
                                 "desc": "Baseline (cấu hình mặc định) vs "
                                         "final (sau tuning).",
                                 "images": [r]})
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"comparison lỗi: {exc}")

    out_html = out_dir / "tuning_report.html"
    render_html_report(args.branch, sections, out_html, trials, best_config)
    logger.info(f"HTML report -> {out_html}")
    print(f"[tuning_report] biểu đồ -> {plots}")
    print(f"[tuning_report] HTML -> {out_html}")


if __name__ == "__main__":
    main()
