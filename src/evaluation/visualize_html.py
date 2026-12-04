"""Đóng gói kết quả đánh giá thành 1 file HTML offline (bước 3.2 — VISUALIZE).

Đặc tả: `docs/visualization.md`, `docs/plan_remaining.md` bước 3.2.

Nguyên tắc:
  - **Offline 100%**: không CDN, không font ngoài, CSS inline, ảnh nhúng base64.
  - Mọi số liệu lấy từ `metrics.json` / `results.json` — KHÔNG hardcode, không sửa tay.
  - Dung lượng mục tiêu < 10 MB (ảnh nén JPEG q80, cạnh dài tối đa 800 px).

Hàm chính:
  - `_img_b64(path, max_side=800)` — resize + nén JPEG rồi trả chuỗi base64.
  - `metrics_table(metrics)` — bảng nhánh / target / accuracy / F1 / ĐẠT-CHƯA ĐẠT.
  - `build_report(run_dir, template_path)` — thay placeholder, ghi `report.html`.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

__all__ = ["_img_b64", "metrics_table", "build_report", "build_demo_page",
           "load_metrics", "PLACEHOLDERS"]

# Danh sách placeholder trong template — dùng để kiểm tra đã thay hết.
PLACEHOLDERS = [
    "PROJECT", "RUN_ID", "COMMIT", "TIME", "CHECKPOINT",
    "METRICS_TABLE", "LOSS_CURVE_IMG", "DATA_DIST_IMG", "TRAIN_SAMPLES",
    "CONFUSION_IMGS", "WEIGHT_CURVE_IMG", "GOOD_SAMPLES", "BAD_CASES",
    "E2E_LATENCY_MS", "THROUGHPUT_RPS", "VRAM_MB",
    "PROBLEM", "INPUT_DESC", "OUTPUT_DESC", "LIMITATIONS", "NEXT_STEPS",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = (REPO_ROOT / ".cursor" / "skills" / "ai-fusion-workflow"
                    / "templates" / "report.html")


# ----------------------------------------------------------------- tiện ích
def load_metrics(run_dir) -> dict:
    """Đọc `metrics.json` (ưu tiên) hoặc `results.json` trong `run_dir`."""
    run_dir = Path(run_dir)
    for ten in ("metrics.json", "results.json"):
        duong_dan = run_dir / ten
        if duong_dan.is_file():
            with open(duong_dan, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        f"Không tìm thấy metrics.json/results.json trong {run_dir}")


def _img_b64(path, max_side: int = 800, quality: int = 80) -> str:
    """Đọc ảnh, resize cạnh dài về `max_side`, nén JPEG q80, trả chuỗi base64.

    Nếu ảnh không tồn tại hoặc không đọc được -> trả chuỗi rỗng (báo cáo vẫn mở được).
    """
    path = Path(path)
    if not path.is_file():
        return ""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow là dependency bắt buộc
        return ""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            canh_dai = max(w, h)
            if canh_dai > max_side:
                # tỉ lệ giữ nguyên
                ty_le = max_side / float(canh_dai)
                im = im.resize((max(1, int(w * ty_le)), max(1, int(h * ty_le))),
                               Image.LANCZOS)
            bo = io.BytesIO()
            im.save(bo, format="JPEG", quality=quality, optimize=True)
            du_lieu = bo.getvalue()
    except Exception:  # noqa: BLE001 - ảnh hỏng không được làm sập cả báo cáo
        return ""
    return base64.b64encode(du_lieu).decode("ascii")


def _anh_html(duong_dan, max_side: int = 800, alt: str = "") -> str:
    """Trả về thẻ `<img>` với src là data URI (hoặc thông báo nếu thiếu ảnh)."""
    duong_dan = Path(duong_dan)
    if not duong_dan.is_file():
        return (f'<p class="meta"><em>Không có ảnh: '
                f'{duong_dan.name} (chạy bước VISUALIZE để tạo).</em></p>')
    b64 = _img_b64(duong_dan, max_side=max_side)
    if not b64:
        return f'<p class="meta"><em>Không đọc được ảnh: {duong_dan.name}</em></p>'
    return (f'<img src="data:image/jpeg;base64,{b64}" alt="{alt or duong_dan.stem}">')


# ----------------------------------------------------------------- bảng metric
def _so_or_dau(gia_tri, mau: str) -> str:
    """Định dạng số hoặc '-' nếu thiếu (tránh f-string lồng nhau trên Python < 3.12)."""
    if gia_tri is None:
        return "-"
    try:
        return format(float(gia_tri), mau.lstrip(".").rjust(1, "0")
                     if mau.startswith(".") else mau)
    except (TypeError, ValueError):
        return str(gia_tri)


def metrics_table(metrics: dict) -> str:
    """Bảng HTML: nhánh / target / accuracy / F1 / latency / ĐẠT-CHƯA ĐẠT.

    Nguồn duy nhất: `metrics["branches"]` + `metrics["fusion"]`.
    """
    if not metrics:
        return "<p><em>Chưa có dữ liệu đánh giá.</em></p>"

    dong = []
    dong.append(
        "<tr><th>Nhánh</th><th>Target</th><th>Accuracy</th><th>F1 macro</th>"
        "<th>Top-2 acc</th><th>Latency (ms)</th><th>Kết quả</th></tr>")

    def _them(ten, res):
        if not res or res.get("skipped"):
            return
        tgt = res.get("target")
        acc = res.get("accuracy")
        f1 = res.get("f1_macro")
        lat = res.get("inference_time_ms")
        if res.get("passed") is True:
            nhan = '<span class="pass">ĐẠT</span>'
        elif res.get("passed") is False:
            nhan = '<span class="fail">CHƯA ĐẠT</span>'
        else:
            nhan = "<span class='meta'>-</span>"
        dong.append(
            "<tr>"
            f"<td><strong>{ten}</strong></td>"
            f"<td>{'-' if tgt is None else format(float(tgt), '.4f')}</td>"
            f"<td>{'-' if acc is None else format(float(acc), '.4f')}</td>"
            f"<td>{'-' if f1 is None else format(float(f1), '.4f')}</td>"
            f"<td>{_so_or_dau(res.get('top2_accuracy'), '.4f')}</td>"
            f"<td>{'-' if lat is None else format(float(lat), '.2f')}</td>"
            f"<td>{nhan}</td></tr>")

    for ten in ("face", "audio"):
        _them(ten, (metrics.get("branches") or {}).get(ten))
    _them("fusion", metrics.get("fusion"))

    # Điều kiện bổ sung: fusion hơn nhánh đơn tốt nhất
    fusion = metrics.get("fusion") or {}
    if "gain_over_best_branch" in fusion:
        dat = fusion
        gain = float(dat["gain_over_best_branch"])
        yeu_cau = dat.get("min_gain_required")
        nhan = ('<span class="pass">ĐẠT</span>' if dat.get("gain_passed")
                else '<span class="fail">CHƯA ĐẠT</span>')
        dong.append(
            "<tr><td><strong>Fusion vs nhánh đơn tốt nhất</strong></td>"
            f"<td>{'-' if yeu_cau is None else f'>= {float(yeu_cau):.4f}'}</td>"
            f"<td colspan=\"2\">{gain:+.4f} (độ chênh accuracy)</td>"
            "<td>-</td><td>-</td>"
            f"<td>{nhan}</td></tr>")

    return "<table>\n" + "\n".join(dong) + "\n</table>"


# ----------------------------------------------------------------- nội dung động
def _bang_per_class(per_class, class_names_vi=None) -> str:
    """Bảng HTML F1/precision/recall từng lớp."""
    if not per_class:
        return "<p><em>Không có dữ liệu per-class.</em></p>"
    dong = ["<tr><th>Lớp</th><th>Precision</th><th>Recall</th>"
            "<th>F1</th><th>Support</th></tr>"]
    for i, d in enumerate(per_class):
        ten = d.get("class", str(i))
        ten_hien = ten
        if class_names_vi and i < len(class_names_vi):
            ten_hien = f"{ten} ({class_names_vi[i]})"
        dong.append(
            f"<tr><td>{ten_hien}</td>"
            f"<td>{float(d.get('precision', 0)):.4f}</td>"
            f"<td>{float(d.get('recall', 0)):.4f}</td>"
            f"<td>{float(d.get('f1', 0)):.4f}</td>"
            f"<td>{int(d.get('support', 0))}</td></tr>")
    return "<table>\n" + "\n".join(dong) + "\n</table>"


def _bang_chi_tiet(metrics: dict) -> str:
    """Bảng chi tiết theo nhánh: confusion matrix + per-class F1."""
    khoi = []
    for ten in ("face", "audio"):
        res = (metrics.get("branches") or {}).get(ten)
        if not res:
            continue
        khoi.append(f"<h3>Nhánh {ten}</h3>")
        khoi.append(_bang_per_class(res.get("per_class"),
                                    metrics.get("class_names_vi")))
    fusion = metrics.get("fusion") or {}
    if fusion.get("per_class"):
        khoi.append("<h3>Fusion</h3>")
        khoi.append(_bang_per_class(fusion["per_class"], metrics.get("class_names_vi")))
    return "\n".join(khoi) if khoi else "<p><em>Không có chi tiết lớp.</em></p>"


def _bang_phan_bo_lop(metrics: dict) -> str:
    """Bảng số mẫu mỗi lớp (support) — suy ra từ per-class của fusion/face."""
    per_class = None
    for nguon in ((metrics.get("fusion") or {}).get("per_class"),
                  ((metrics.get("branches") or {}).get("face") or {}).get("per_class")):
        if nguon:
            per_class = nguon
            break
    if not per_class:
        return "<p><em>Không có thống kê lớp.</em></p>"
    dong = ["<tr><th>Lớp</th><th>Số mẫu (support)</th></tr>"]
    for i, d in enumerate(per_class):
        dong.append(f"<tr><td>{d.get('class', str(i))}</td>"
                    f"<td>{int(d.get('support', 0))}</td></tr>")
    return "<table>\n" + "\n".join(dong) + "\n</table>"


def _mau_tot_kem(metrics: dict) -> tuple[str, str]:
    """(good_samples_html, bad_cases_html).

    Vì `metrics.json` không lưu ảnh mẫu, phần này báo cáo **dựa trên metric thật**
    (lớp có F1 cao nhất = mẫu tốt; lớp có F1 thấp nhất = case tệ nhất),
    kèm số liệu truy được về `metrics.json`.
    """
    per_class = None
    for nguon in ((metrics.get("fusion") or {}).get("per_class"),
                  ((metrics.get("branches") or {}).get("face") or {}).get("per_class")):
        if nguon:
            per_class = nguon
            break
    if not per_class:
        return ("<p><em>Không có dữ liệu per-class để chọn mẫu.</em></p>",
                "<p><em>Không có dữ liệu per-class để chọn case tệ nhất.</em></p>")

    sap_xep = sorted(per_class, key=lambda d: float(d.get("f1", 0.0)), reverse=True)
    tot = sap_xep[:3]
    te = sap_xep[-3:][::-1]

    html_tot = ["<ul>"]
    for d in tot:
        html_tot.append(
            f"<li><strong>{d.get('class')}</strong> — F1={float(d.get('f1', 0)):.4f}, "
            f"precision={float(d.get('precision', 0)):.4f}, "
            f"recall={float(d.get('recall', 0)):.4f}, "
            f"support={int(d.get('support', 0))}</li>")
    html_tot.append("</ul>")

    html_te = ["<ul>"]
    for d in te:
        html_te.append(
            f"<li><strong>{d.get('class')}</strong> — F1={float(d.get('f1', 0)):.4f}, "
            f"precision={float(d.get('precision', 0)):.4f}, "
            f"recall={float(d.get('recall', 0)):.4f}, "
            f"support={int(d.get('support', 0))}</li>")
    html_te.append("</ul>")
    html_te.append("<p class=\"meta\"><em>Lưu ý: case tệ nhất được xếp theo F1 thấp nhất "
                   "theo lớp; ảnh mẫu cụ thể không được lưu trong metrics.json "
                   "(xem <code>docs/evaluation.md</code>).</em></p>")
    return "\n".join(html_tot), "\n".join(html_te)


def _do_dong_khi(thu_muc_plots: Path, ten: str, max_side: int = 800) -> str:
    duong_dan = Path(thu_muc_plots) / f"{ten}.png"
    if not duong_dan.is_file():
        return (f'<p class="meta"><em>Không có ảnh: {ten}.png '
                f'(chạy <code>python -m src.evaluation.visualize</code>).</em></p>')
    return _anh_html(duong_dan, max_side=max_side, alt=ten)


def _confusion_imgs(thu_muc_plots: Path, max_side: int = 800) -> str:
    """HTML nhúng 3 ma trận nhầm lẫn (mặt / tiếng / fusion) — nhóm nội dung bắt buộc."""
    khoi = []
    for ten, nhan in (("confusion_face", "Nhánh mặt"),
                      ("confusion_audio", "Nhánh tiếng"),
                      ("confusion_fusion", "Fusion")):
        duong_dan = Path(thu_muc_plots) / f"{ten}.png"
        if not duong_dan.is_file():
            continue
        khoi.append(f"<figure><figcaption>{nhan}</figcaption>"
                    f"{_anh_html(duong_dan, max_side=max_side, alt=nhan)}</figure>")
    if not khoi:
        return ("<p class=\"meta\"><em>Chưa có ảnh ma trận nhầm lẫn — "
                "chạy <code>python -m src.evaluation.visualize --run-dir &lt;run&gt;</code>"
                " sau khi có <code>metrics.json</code>.</em></p>")
    return '<div class="grid">' + "".join(khoi) + "</div>"


def _per_class_imgs(thu_muc_plots: Path, max_side: int = 800) -> str:
    """HTML nhúng biểu đồ F1 từng lớp."""
    khoi = []
    for ten, nhan in (("per_class_f1_face", "F1 từng lớp — mặt"),
                      ("per_class_f1_audio", "F1 từng lớp — tiếng"),
                      ("per_class_f1_fusion", "F1 từng lớp — fusion")):
        duong_dan = Path(thu_muc_plots) / f"{ten}.png"
        if not duong_dan.is_file():
            continue
        khoi.append(f"<figure><figcaption>{nhan}</figcaption>"
                    f"{_anh_html(duong_dan, max_side=max_side, alt=nhan)}</figure>")
    if not khoi:
        return ""
    return '<div class="grid">' + "".join(khoi) + "</div>"


def _weight_curve_img(thu_muc_plots: Path, max_side: int = 800) -> str:
    """HTML nhúng đường cong hiệu năng fusion theo trọng số `w_face`."""
    duong_dan = Path(thu_muc_plots) / "weight_curve.png"
    if not duong_dan.is_file():
        return ""
    return ("<figure><figcaption>Hiệu năng fusion theo trọng số w_face</figcaption>"
            f"{_anh_html(duong_dan, max_side=max_side, alt='weight curve')}</figure>")


def _gioi_han_dong(noi_dung: str) -> str:
    """Giữ nguyên nội dung nhiều dòng, chỉ thay ký tự `$` trong placeholder."""
    return noi_dung


# ----------------------------------------------------------------- build report
def build_report(run_dir, template_path=None, out_path=None, project: str = None,
                 metrics: dict = None) -> Path:
    """Sinh `report.html` tự chứa từ `metrics.json` + ảnh trong `run_dir/plots/`.

    - `template_path` mặc định lấy từ skill `.cursor/skills/ai-fusion-workflow/templates/report.html`.
    - `out_path` mặc định `<run_dir>/report.html`.
    - Trả về `Path` file đã ghi.
    """
    run_dir = Path(run_dir)
    metrics = metrics if metrics is not None else load_metrics(run_dir)
    template_path = Path(template_path) if template_path else DEFAULT_TEMPLATE
    if not template_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy template HTML: {template_path}")
    out_path = Path(out_path) if out_path else run_dir / "report.html"

    html = template_path.read_text(encoding="utf-8")
    thu_muc_plots = run_dir / "plots"

    # ---- thông tin chung
    ten_du_an = project or metrics.get("project") or "Emotion Fusion (Face + Audio)"
    run_id = str(metrics.get("time") or run_dir.name)
    commit = metrics.get("git_commit") or "-"
    thoi_gian = metrics.get("timestamp") or run_id
    ckpt = _chuoi_checkpoint(metrics)
    so_lop = metrics.get("num_classes")
    nhan_en = metrics.get("class_names") or []
    nhan_vi = metrics.get("class_names_vi") or []

    thay = {
        "PROJECT": ten_du_an,
        "RUN_ID": run_id,
        "COMMIT": str(commit),
        "TIME": str(thoi_gian),
        "CHECKPOINT": ckpt,
        "PROBLEM": metrics.get("problem") or (
            "Dự đoán cảm xúc của con người từ ảnh khuôn mặt (mặt) và giọng nói (tiếng)."),
        "INPUT_DESC": metrics.get("input_desc") or (
            "Ảnh khuôn mặt xám 48×48 px + đoạn âm thanh 16 kHz mono 4 giây "
            "(Mel-spectrogram 128×128)."),
        "OUTPUT_DESC": metrics.get("output_desc") or (
            f"Nhãn cảm xúc trong {so_lop or len(nhan_en)} lớp "
            f"({', '.join(nhan_en) if nhan_en else 'xem bảng metric'}) "
            "kèm vector xác suất và độ tin cậy."),
        "METRICS_TABLE": metrics_table(metrics),
        "LOSS_CURVE_IMG": _do_dong_khi(thu_muc_plots, "loss_curve"),
        "DATA_DIST_IMG": _bang_phan_bo_lop(metrics),
        "TRAIN_SAMPLES": _bang_chi_tiet(metrics) + _per_class_imgs(thu_muc_plots),
        "CONFUSION_IMGS": _confusion_imgs(thu_muc_plots),
        "WEIGHT_CURVE_IMG": _weight_curve_img(thu_muc_plots),
        "GOOD_SAMPLES": _mau_tot_kem(metrics)[0],
        "BAD_CASES": _mau_tot_kem(metrics)[1],
        "E2E_LATENCY_MS": _dinh_dang_so(metrics.get("e2e_latency_ms")
                                       or (metrics.get("fusion") or {}).get("e2e_latency_ms"),
                                       "{:.2f}"),
        "THROUGHPUT_RPS": _dinh_dang_so(metrics.get("throughput_rps"), "{:.2f}"),
        "VRAM_MB": _dinh_dang_so(metrics.get("vram_mb"), "{:.1f}"),
        "LIMITATIONS": metrics.get("limitations") or _limitation_mac_dinh(metrics),
        "NEXT_STEPS": metrics.get("next_steps") or _next_steps_mac_dinh(metrics),
    }

    for khoa, gia_tri in thay.items():
        html = html.replace(f"${khoa}", str(gia_tri))

    # ---- thay placeholder còn sót (ví dụ $RUN_ID trong <title>) — đã xử lý ở trên
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    con_sot = sorted({m for m in re.findall(r"\$([A-Z_]+)", html)})
    if con_sot:
        print(f"[report] Warning: còn placeholder chưa thay: {con_sot}")
    return out_path


def _dinh_dang_so(gia_tri, mau: str) -> str:
    if gia_tri is None:
        return "-"
    try:
        return mau.format(float(gia_tri))
    except (TypeError, ValueError):
        return str(gia_tri)


def _chuoi_checkpoint(metrics: dict) -> str:
    """Chuỗi checkpoint dùng trong báo cáo (2 nhánh nếu có)."""
    ck = []
    for ten in ("face", "audio"):
        p = ((metrics.get("branches") or {}).get(ten) or {}).get("checkpoint")
        if p:
            ck.append(f"{ten}: {p}")
    if not ck:
        return "-"
    return " | ".join(ck)


def _limitation_mac_dinh(metrics: dict) -> str:
    """Limitations mặc định — nội dung khoa học, không bịa số liệu."""
    dong = []
    fusion = metrics.get("fusion") or {}
    if fusion.get("note"):
        dong.append(f"<li>{fusion['note']}</li>")
    else:
        dong.append(
            "<li>Ảnh mặt và âm thanh đến từ các bộ dữ liệu gốc <strong>độc lập</strong> "
            "(không phải cùng một người), nên cặp đánh giá fusion là ghép ngẫu nhiên "
            "theo cùng nhãn cảm xúc.</li>")
    dong.append(
        "<li>Ảnh khuôn mặt 48×48 xám và phổ Mel 128×128 làm mất nhiều chi tiết "
        "vi mô (nét mắt, môi, tạo âm) — giới hạn của mô hình CNN nhỏ.</li>")
    if fusion.get("w_source") == "cli":
        dong.append(
            "<li>Trọng số fusion do CLI truyền vào, <strong>không</strong> được tối ưu "
            "trên tập val như quy trình chuẩn khuyến nghị.</li>")
    dong.append(
        "<li>Chưa đánh giá trên dữ liệu ngoài miền (domain shift) ngoài các nguồn "
        "gốc của tập huấn luyện.</li>")
    return "<ul>\n" + "\n".join(dong) + "\n</ul>"


def _next_steps_mac_dinh(metrics: dict) -> str:
    """Next steps mặc định — suy ra từ kết quả pass/fail thật."""
    dong = []
    for ten in ("face", "audio", "fusion"):
        res = (metrics.get("branches") or {}).get(ten) or (metrics.get("fusion") or {})
        if not res or res.get("skipped"):
            continue
        if res.get("passed") is False:
            dong.append(f"<li>Nhánh <strong>{ten}</strong> chưa đạt ngưỡng — cần "
                        f"tuning hoặc thu thập thêm dữ liệu.</li>")
        elif res.get("passed") is True:
            dong.append(f"<li>Nhánh <strong>{ten}</strong> đã đạt ngưỡng — "
                        f"chốt cấu hình tối ưu và ghi vào <code>docs/progress_status.md</code>.</li>")
    fusion = metrics.get("fusion") or {}
    if fusion.get("gain_passed") is False:
        dong.append("<li>Fusion chưa vượt nhánh đơn tốt nhất đủ ngưỡng — "
                    "cân nhắc đổi cơ chế fusion (arithmetic/geometric) "
                    "hoặc thêm modality.</li>")
    if not dong:
        dong.append("<li>Chốt cấu hình tối ưu, chạy lại eval trên model cuối, "
                    "render lại báo cáo.</li>")
    return "<ul>\n" + "\n".join(dong) + "\n</ul>"


# ----------------------------------------------------------------- trang demo
def build_demo_page(result: dict, out_path, image_path=None, title: str = "Demo") -> Path:
    """Sinh `index.html` rút gọn cho demo (bước 4.2).

    - Nội dung lấy từ `result.json` (emotion, confidence, probs_fused, latency).
    - Ảnh đầu vào nhúng base64 (nếu có) — vẫn mở offline.
    """
    out_path = Path(out_path)
    nhan = result.get("class_names") or []
    probs = result.get("probs_fused") or []

    dong_prob = ""
    if probs and nhan:
        dong_prob = "<table>\n<tr><th>Lớp</th><th>Xác suất</th></tr>"
        for i, p in enumerate(probs):
            ten = nhan[i] if i < len(nhan) else str(i)
            dong_prob += f"<tr><td>{ten}</td><td>{float(p):.6f}</td></tr>"
        dong_prob += "\n</table>"

    anh = ""
    if image_path and Path(image_path).is_file():
        b64 = _img_b64(image_path, max_side=480)
        if b64:
            anh = (f'<p><img src="data:image/jpeg;base64,{b64}" '
                   f'style="max-width:320px;border:1px solid #ddd"></p>')

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 760px; margin: 24px auto; padding: 0 16px;
         color: #222; line-height: 1.6; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
  th {{ background: #f2f2f2; }}
  .pass {{ color: #0a7b2e; font-weight: bold; }}
  .fail {{ color: #b00020; font-weight: bold; }}
  .meta {{ color: #555; font-size: 14px; }}
  .emotion {{ font-size: 30px; font-weight: bold; color: #2b6cb0; }}
</style>
</head>
<body>
  <h1>Kết quả dự đoán cảm xúc</h1>
  <p class="emotion">{result.get('emotion', '-')}</p>
  <p class="meta">Độ tin cậy: <strong>{float(result.get('confidence', 0)):.4f}</strong>
     | Thời gian suy luận: <strong>{float(result.get('inference_time_ms', 0)):.2f} ms</strong>
     | Phương pháp fusion: <strong>{result.get('method', 'geometric')}</strong>
     | w_face = <strong>{result.get('w_face', '-')}</strong></p>
  {anh}
  <h2>Phân bố xác suất sau fusion</h2>
  {dong_prob}
  <h2>Chi tiết</h2>
  <p class="meta">Nguồn sự thật: <code>result.json</code> trong thư mục kết quả demo.</p>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
