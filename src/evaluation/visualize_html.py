"""Render report.html offline 100% tu metrics.json + plots/.

Theo chuan skill `ai-fusion-workflow/modules/visualization.md`:
  - 1 file HTML duy nhất, mo bang double-click, khong CDN, khong font ngoai.
  - CSS inline, anh nhung base64.
  - Bat buoc co: bang metric pass/fail, do thi loss, mau tot/xau, case te nhat,
    latency pipeline.
  - So trong HTML phai khop 100% metrics.json — khong hardcode.

Dung:
  python -m src.evaluation.visualize_html --run-dir results/runs/<ts>
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path


CSS = """
:root{--bg:#0f1216;--card:#171c22;--fg:#e6edf3;--mut:#8b949e;
--ok:#3fb950;--bad:#f85149;--acc:#58a6ff;--bd:#30363d}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--fg);
font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
line-height:1.55}
h1{margin:0 0 4px;font-size:24px}
h2{margin:28px 0 12px;font-size:18px;border-bottom:1px solid var(--bd);
padding-bottom:6px}
h3{margin:18px 0 8px;font-size:15px;color:var(--acc)}
.meta{color:var(--mut);font-size:13px;margin:2px 0}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;
padding:16px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
th,td{border:1px solid var(--bd);padding:7px 10px;text-align:left}
th{background:#1c232c;font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.pass{color:var(--ok);font-weight:700}
.fail{color:var(--bad);font-weight:700}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));
gap:14px}
figure{margin:0;text-align:center}
figure img{max-width:100%;height:auto;border-radius:8px;
border:1px solid var(--bd);background:#fff}
figcaption{color:var(--mut);font-size:12px;margin-top:6px}
.badge{display:inline-block;background:#1c232c;border:1px solid var(--bd);
border-radius:999px;padding:2px 10px;margin:2px 4px 2px 0;font-size:12px}
.kv{display:grid;grid-template-columns:190px 1fr;gap:6px 14px;font-size:14px}
.kv dt{color:var(--mut)}
.kv dd{margin:0;font-variant-numeric:tabular-nums}
code{background:#1c232c;padding:1px 6px;border-radius:4px;font-size:13px}
"""


def _img_b64(path: str | Path, max_side: int = 800) -> str:
    """Nhung anh base64 (resize canh dai ve max_side, nen JPEG q80)."""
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
        try:
            return base64.b64encode(p.read_bytes()).decode("ascii")
        except Exception:
            return ""


def _fig(name: str, caption: str) -> str:
    """Khoi figure tu file trong plots/ (duong dan tuyet doi theo ten)."""
    b64 = _img_b64(name)
    if not b64:
        return f"<p class='meta'>Thieu anh: {html.escape(Path(name).name)}</p>"
    return (f"<figure><img src='data:image/jpeg;base64,{b64}'>"
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def _metrics_table(splits: dict) -> str:
    """Bang metric pass/fail cho tat ca split."""
    rows = []
    for sp, blk in splits.items():
        for name, v in blk.get("metrics", {}).items():
            tgt = v.get("target")
            passed = v.get("passed")
            status = ("<span class='pass'>PASS</span>" if passed
                      else ("<span class='fail'>FAIL</span>" if passed is False
                            else "<span class='meta'>-</span>"))
            rows.append(
                f"<tr><td>{html.escape(sp)}</td><td>{html.escape(name)}</td>"
                f"<td class='num'>{v.get('value', 0):.4f}</td>"
                f"<td class='num'>{(f'{tgt:.4f}' if tgt is not None else '-')}</td>"
                f"<td>{status}</td></tr>")
    if not rows:
        return "<p class='meta'>Khong co metric.</p>"
    return ("<table><tr><th>Split</th><th>Metric</th><th class='num'>Giá trị"
            "</th><th class='num'>Target</th><th>Trạng thái</th></tr>"
            + "".join(rows) + "</table>")


def _per_class_table(splits: dict, split: str = "test") -> str:
    """Bang F1/precision/recall theo tung lop."""
    blk = splits.get(split)
    if not blk or not blk.get("per_class"):
        return "<p class='meta'>Khong co du lieu per-class.</p>"
    rows = []
    for c in blk["per_class"]:
        rows.append(
            f"<tr><td>{c['id']}</td><td>{html.escape(c['emotion'])}</td>"
            f"<td>{html.escape(c.get('emotion_vi', ''))}</td>"
            f"<td class='num'>{c['precision']:.4f}</td>"
            f"<td class='num'>{c['recall']:.4f}</td>"
            f"<td class='num'>{c['f1']:.4f}</td>"
            f"<td class='num'>{c['support']}</td></tr>")
    return ("<table><tr><th>ID</th><th>Nhãn</th><th>Tiếng Việt</th>"
            "<th class='num'>Precision</th><th class='num'>Recall</th>"
            "<th class='num'>F1</th><th class='num'>Support</th></tr>"
            + "".join(rows) + "</table>")


def _error_section(splits: dict) -> str:
    """Top case sai + lop yeu nhat (error analysis theo skill)."""
    blk = splits.get("test") or next(iter(splits.values()), {})
    ea = blk.get("error_analysis") or {}
    if not ea:
        return "<p class='meta'>Khong co error analysis.</p>"
    out = [f"<p>Số mẫu sai: <code>{ea.get('n_wrong', 0)}</code></p>"]

    worst = ea.get("worst_classes") or []
    if worst:
        rows = "".join(
            f"<tr><td>{html.escape(w['emotion'])}</td>"
            f"<td class='num'>{w['support']}</td>"
            f"<td class='num'>{w['recall']:.4f}</td>"
            f"<td class='num'>{w['fn']}</td></tr>" for w in worst)
        out.append("<h3>Lớp yếu nhất (recall thấp)</h3>"
                   "<table><tr><th>Lớp</th><th class='num'>Support</th>"
                   "<th class='num'>Recall</th><th class='num'>FN</th></tr>"
                   + rows + "</table>")

    conf = ea.get("top_confusions") or []
    if conf:
        from src.models.fusion import EMOTIONS
        rows = "".join(
            f"<tr><td>{EMOTIONS[c['true']] if c['true'] < len(EMOTIONS) else c['true']}</td>"
            f"<td>{EMOTIONS[c['pred']] if c['pred'] < len(EMOTIONS) else c['pred']}</td>"
            f"<td class='num'>{c['count']}</td></tr>" for c in conf)
        out.append("<h3>Top nhầm lẫn</h3>"
                   "<table><tr><th>Thực tế</th><th>Dự đoán</th>"
                   "<th class='num'>Số lần</th></tr>" + rows + "</table>")
    return "".join(out)


def build_report(run_dir: str | Path, out_path: str | Path | None = None,
                 project: str = "Emotion Fusion") -> Path:
    """Render report.html tu metrics.json + plots/ trong run_dir."""
    run_dir = Path(run_dir)
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Thieu {mpath}")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    splits = m.get("splits", {})
    plots = run_dir / "plots"

    out = Path(out_path) if out_path else run_dir / "report.html"

    # --- header ---
    parts = [
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{html.escape(project)} — Report</title>",
        f"<style>{CSS}</style></head><body>",
        f"<h1>{html.escape(project)} — Báo cáo đánh giá</h1>",
        f"<p class='meta'>Nhánh: <code>{html.escape(str(m.get('branch', '-')))}</code>"
        f" &nbsp;|&nbsp; Variant: <code>{html.escape(str(m.get('variant', '-')))}</code>"
        f" &nbsp;|&nbsp; Commit: <code>{html.escape(str(m.get('commit', '-')))}</code></p>",
        f"<p class='meta'>Thời điểm: {html.escape(str(m.get('time', '-')))}"
        f" &nbsp;|&nbsp; Thiết bị: {html.escape(str(m.get('device', '-')))}"
        f" &nbsp;|&nbsp; Checkpoint: <code>{html.escape(str(m.get('checkpoint', '-')))}</code></p>",
    ]

    # --- 1. Bang metric pass/fail ---
    parts.append("<div class='card'><h2>1. Kết quả so với target</h2>")
    parts.append(_metrics_table(splits))
    parts.append("</div>")

    # --- 2. Loss curve ---
    hist = m.get("history")
    if hist:
        parts.append("<div class='card'><h2>2. Đường cong huấn luyện</h2>")
        parts.append(_fig(plots / "loss_curve.png", "Train / validation loss"))
        parts.append("</div>")

    # --- 3. Confusion matrix ---
    parts.append("<div class='card'><h2>3. Ma trận nhầm lẫn</h2><div class='grid'>")
    for sp in splits:
        parts.append(_fig(plots / f"confusion_{sp}.png",
                           f"Confusion matrix — {sp.upper()}"))
    parts.append("</div></div>")

    # --- 4. Per-class ---
    parts.append("<div class='card'><h2>4. Chi tiết theo lớp (test)</h2>")
    parts.append(_per_class_table(splits, "test"))
    parts.append("</div>")

    # --- 5. Error analysis ---
    parts.append("<div class='card'><h2>5. Phân tích lỗi</h2>")
    parts.append(_error_section(splits))
    parts.append("</div>")

    # --- 6. Latency / thong tin pipeline ---
    parts.append("<div class='card'><h2>6. Hiệu năng</h2><dl class='kv'>")
    for sp, blk in splits.items():
        mt = blk.get("metrics", {})
        it = mt.get("inference_time_ms", {}).get("value")
        tp = mt.get("throughput_per_sec", {}).get("value")
        parts.append(f"<dt>{html.escape(sp)} — inference time</dt>"
                     f"<dd>{it:.2f} ms/mẫu</dd>" if it is not None else "")
        if tp is not None:
            parts.append(f"<dt>{html.escape(sp)} — throughput</dt>"
                         f"<dd>{tp:.1f} mẫu/giây</dd>")
        parts.append(f"<dt>{html.escape(sp)} — số mẫu</dt>"
                     f"<dd>{blk.get('n_samples', '-')}</dd>")
    if m.get("n_parameters"):
        parts.append(f"<dt>Số tham số model</dt>"
                     f"<dd>{m['n_parameters'] / 1e6:.2f}M</dd>")
    parts.append("</dl></div>")

    parts.append("</body></html>")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="Render report.html tu metrics.json")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--project", default="Emotion Fusion")
    args = ap.parse_args()
    p = build_report(args.run_dir, args.out, args.project)
    size = p.stat().st_size / 1e6
    print(f"[report] {p} ({size:.2f} MB)")


if __name__ == "__main__":
    main()
