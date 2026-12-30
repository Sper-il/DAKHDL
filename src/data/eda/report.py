"""Xuất báo cáo HTML tự chứa (offline, nhúng base64) và tóm tắt JSON."""

from __future__ import annotations

import base64
import html
import json
import re
from typing import Any

from ..common import EMOTION_VI, EMOTIONS, OUT, PLOTS
from .summary_assessment import build_section3_assessment


def img_tag(filename: str) -> str:
    data = (PLOTS / filename).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="{html.escape(filename)}" loading="lazy">'


def fmt_num(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.3f}".rstrip("0").rstrip(".")
    if isinstance(v, int):
        return f"{v:,}"
    return html.escape(str(v))


def table(headers: list[str], rows: list[list[Any]], cls: str = "") -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{fmt_num(c)}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def stat_card(title: str, q: dict[str, Any], unit: str = "") -> str:
    """Thẻ thống kê: 4 KPI (Min / Trung vị / Trung bình / Max) + thanh phân vị IQR."""
    if not q:
        return ""
    lo, hi = q.get("min", 0.0), q.get("max", 0.0)
    span = hi - lo

    def pct(v: Any) -> float:
        if span <= 0 or v is None:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (float(v) - lo) / span))

    q1, med, mean, q3 = q.get("q1"), q.get("median"), q.get("mean"), q.get("q3")
    box_left = pct(q1)
    box_width = max(pct(q3) - box_left, 0.8)
    kpis = [
        ("Min", q.get("min"), ""),
        ("Trung vị", med, "med"),
        ("Trung bình", mean, ""),
        ("Max", q.get("max"), ""),
    ]
    kpi_html = "".join(
        f'<div class="kpi {cls}"><div class="lbl">{label}</div>'
        f'<div class="val">{fmt_num(val)}</div></div>'
        for label, val, cls in kpis
    )
    bar = (
        '<div class="iqr-wrap">'
        '<div class="iqr-track"></div>'
        f'<div class="iqr-box" style="left:{box_left:.2f}%;width:{box_width:.2f}%"></div>'
        '<div class="iqr-min" style="left:0%"></div>'
        f'<div class="iqr-med" style="left:{pct(med):.2f}%"></div>'
        f'<div class="iqr-mean" style="left:{pct(mean):.2f}%"></div>'
        '<div class="iqr-max" style="left:calc(100% - 3px)"></div>'
        '</div>'
        '<div class="iqr-legend">Xanh đậm: trung vị · Vàng: trung bình · Khối xanh nhạt: Q1–Q3 (IQR)</div>'
    )
    detail = (
        '<details class="stat-detail"><summary>Xem đầy đủ phân vị (P1 – P99)</summary>'
        + table(
            ["P1", "P5", "Q1", "Trung vị", "Q3", "P95", "P99"],
            [[q.get(k, "—") for k in ["p01", "p05", "q1", "median", "q3", "p95", "p99"]]],
        )
        + "</details>"
    )
    unit_html = f'<span class="unit">{html.escape(unit)}</span>' if unit else ""
    return (
        f'<div class="stat-card"><div class="stat-title"><span>{html.escape(title)}</span>{unit_html}</div>'
        f'<div class="kpi-row">{kpi_html}</div>{bar}{detail}</div>'
    )


def stat_panel(items: list[tuple[str, dict[str, Any], str]]) -> str:
    return '<div class="stat-panel">' + "".join(
        stat_card(title, q, unit) for title, q, unit in items if q
    ) + "</div>"


def quant_table(q: dict[str, Any]) -> str:
    if not q:
        return "<p class='muted'>Không có dữ liệu</p>"
    order = ["min", "p01", "p05", "q1", "median", "mean", "q3", "p95", "p99", "max"]
    return table(["Thống kê"] + order, [["Giá trị"] + [q.get(o, "—") for o in order]])


def build_conclusions(all_results: dict[str, Any], cross: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for name, r in all_results.items():
        imb = r["imbalance"]
        out.append(
            f"<b>{name}</b>: {r['total_files']:,} mẫu, {len([c for c in r['label_counts'].values() if c > 0])} lớp, "
            f"{r['errors']['broken_count']} file lỗi, {r['errors']['duplicate_excess']} bản trùng nội bộ; "
            f"mất cân bằng <b>{imb['severity']}</b> (Gini {imb['gini']:.3f}, lớp nhiều nhất "
            f"<code>{imb['max_class']}</code>, ít nhất <code>{imb['min_class']}</code>, tỷ lệ {imb['max_min_ratio']}×)."
        )
    for name, r in {k: v for k, v in all_results.items() if v["modality"] == "image"}.items():
        q, fd = r["quality"], r["face_detection"]
        out.append(
            f"<b>{name} (ảnh)</b>: {r['resolution']['unique']} độ phân giải, "
            f"{q['percentages']['any_issue']}% ảnh có ít nhất một vấn đề chất lượng "
            f"(mờ {q['percentages']['blurry']}%, nhiễu {q['percentages']['noisy']}%, "
            f"thiếu sáng {q['percentages']['dark']}%); Haar Cascade phát hiện khuôn mặt "
            f"{fd['detected_rate']}% ảnh."
        )
    for name, r in {k: v for k, v in all_results.items() if v["modality"] == "audio"}.items():
        q = r["quality"]
        out.append(
            f"<b>{name} (âm thanh)</b>: thời lượng median {r['duration']['median']} s "
            f"(min {r['duration']['min']} s, max {r['duration']['max']} s), "
            f"RMS median {q['rms_dbfs']['median']} dBFS, nền nhiễu median {q['noise_floor_dbfs']['median']} dBFS, "
            f"tỷ lệ khoảng lặng median {q['silence_ratio']['median']}, "
            f"clipping {q['counts']['clipping']} file, nhiễu nền cao {q['counts']['noisy']} file."
        )
    out.append(
        f"<b>Rò rỉ liên bộ</b>: {cross['total_cross_collisions']} file trùng SHA-256 giữa các cặp cùng modality — "
        "4 bộ dữ liệu độc lập về nội dung."
    )
    return out


def build_recommendations() -> list[str]:
    return [
        "Chuẩn hóa độ phân giải ảnh về cùng kích thước (ví dụ 112×112 hoặc 224×224) và chuyển sang RGB/gray đồng nhất; "
        "cân nhắc CLAHE cho ảnh thiếu sáng, lọc trung vị nhẹ cho ảnh nhiễu, giữ lại ảnh mờ vừa phải để tránh mất mẫu lớp hiếm.",
        "Với ảnh không phát hiện được khuôn mặt bằng Haar Cascade, không xóa ngay: dùng crop theo vị trí trung tâm "
        "hoặc kiểm tra trực quan vì Haar Cascade thường nhạy với ảnh 48×48 và góc nghiêng; chỉ loại ảnh hỏng/thực sự không có mặt.",
        "Xử lý mất cân bằng nhãn ở <code>face_train</code> (disgust rất ít) bằng class-weighted loss hoặc strategic "
        "oversampling trong tập train; <b>không</b> áp dụng oversampling cho tập validation/test.",
        "Đồng nhất sample rate về 16 kHz hoặc 22.05 kHz, mono, chuẩn hóa RMS/peak (ví dụ peak normalization hoặc "
        "loudness -20 dBFS), cắt/pad về thời lượng cố định; tính log-mel spectrogram hoặc MFCC làm đặc trưng đầu vào.",
        "Giữ khoảng lặng đầu/cuối ở mức hợp lý (trim chỉ đoạn im lặng quá dài) để không làm mất thông tin ngữ điệu cảm xúc.",
        "Dùng StratifiedGroupKFold theo actor/speaker cho phần train/validation của RAVDESS (24 actor) để tránh rò rỉ danh tính; "
        "với FER+/RAF-DB tách theo hash ảnh.",
        "Không dùng late fusion ảnh+giọng nói theo cặp cùng người vì 4 bộ nguồn độc lập không có cặp đôi danh tính; "
        "nếu cần fusion, chỉ fusion ở mức dự đoán cảm xúc trên cùng một mẫu thử độc lập.",
    ]


def _badge_severity(sev: str) -> str:
    cls = "bad" if sev in ("nghiêm trọng", "cao") else "warn" if sev in ("trung bình",) else "ok"
    return f'<span class="badge {cls}">{html.escape(str(sev))}</span>'


def build_section3_html(section3: dict[str, Any]) -> str:
    """Dựng mục 3 (3.1–3.7) chi tiết của Các bước EDA."""
    parts: list[str] = []
    parts.append('<section id="muc3"><h2>3. Tổng hợp và đánh giá chất lượng dữ liệu (3.1 – 3.7)</h2>')
    parts.append(
        '<p class="muted">Mục này tổng hợp từ Image EDA (mục 1) và Audio EDA (mục 2). '
        'Manifest chia tập được ghi tại <code>results/eda/splits/</code> và là nguồn khóa duy nhất cho các bước huấn luyện sau: '
        'không chia lại ngẫu nhiên, mọi thống kê chuẩn hóa / class weight / augmentation chỉ fit trên train split.</p>'
    )
    parts.append(f"<figure>{img_tag('13_domain_shift.png')}</figure>")

    # 3.1 Vấn đề phát hiện
    parts.append('<h3>3.1. Tổng hợp các vấn đề phát hiện được trong quá trình EDA</h3>')
    parts.append(table(
        ["ID", "Mức độ", "Phạm vi", "Vấn đề", "Bằng chứng định lượng", "Ảnh hưởng", "Hành động"],
        [[i["id"], i["severity"], i["scope"], i["issue"], i["evidence"], i["impact"], i["action"]] for i in section3["3_1_issues"]],
    ))

    # 3.2 Mất cân bằng
    parts.append('<h3>3.2. Đánh giá mức độ mất cân bằng giữa các lớp</h3>')
    imb_rows = []
    for name, d in section3["3_2_imbalance"]["datasets"].items():
        imb_rows.append([
            name, d["gini"], d["normalized_entropy"], f'{d["max_class"]} / {d["min_class"]}',
            d["max_min_ratio"], d["severity"], d["interpretation"],
        ])
    parts.append(table(
        ["Bộ dữ liệu", "Gini", "Entropy chuẩn hóa", "Lớp lớn nhất / ít nhất", "Tỷ lệ max/min", "Mức độ", "Diễn giải"],
        imb_rows,
    ))
    parts.append(
        '<p>Trọng số lớp cân bằng khuyến nghị cho train: <code>w_c = N_train / (7 × N_c)</code> '
        '(tính lại trên train split trong lúc huấn luyện để tránh dùng phân phối test).</p>'
    )
    for name, d in section3["3_2_imbalance"]["datasets"].items():
        parts.append(f"<h4>{html.escape(name)} — chi tiết từng lớp</h4>")
        rows = []
        for label, v in d["per_label"].items():
            rows.append([
                f"{label} ({EMOTION_VI.get(label, label)})", v["count"], v["percentage"],
                v["expected_count_if_balanced"], v["deviation_percentage_points"],
                v["relative_to_balanced_pct"], v["balanced_class_weight"], v["status"],
            ])
        parts.append(table(
            ["Lớp", "Số mẫu", "Tỷ lệ (%)", "Kỳ vọng nếu cân bằng", "Lệch so với cân bằng (điểm %)",
             "So với cân bằng (%)", "Trọng số cân bằng", "Đánh giá"],
            rows,
        ))

    # 3.3 Lỗi / trùng / thiếu
    parts.append('<h3>3.3. Xác định dữ liệu lỗi, trùng lặp và thiếu</h3>')
    miss_rows = []
    for name, d in section3["3_3_missing_errors_duplicates"]["datasets"].items():
        miss_rows.append([
            name, d["total_files"], d["readable"], d["unreadable"], d["unreadable_rate_pct"],
            d["duplicate_groups"], d["duplicate_excess"],
            ", ".join(d["missing_emotion_labels"]) or "không thiếu lớp",
            str(d["missing_values_or_coverage_gaps"]),
            "; ".join(d["format_anomalies"]),
            d["verdict"],
        ])
    parts.append(table(
        ["Bộ dữ liệu", "Tổng file", "Đọc được", "File lỗi", "Tỷ lệ lỗi (%)", "Nhóm trùng", "Trùng dư",
         "Lớp bị thiếu", "Khoảng trống đặc trưng / phủ sóng", "Bất thường định dạng", "Kết luận"],
        miss_rows,
    ))
    cross3 = section3["3_3_missing_errors_duplicates"]
    parts.append(
        f'<p><span class="badge ok">Va chạm SHA-256 liên bộ cùng modality: {cross3["cross_dataset_total_collisions"]}</span> '
        f'{html.escape(cross3["conclusion"])}</p>'
    )
    parts.append(table(
        ["Cặp so sánh", "Modality", "File trùng hash"],
        [[k, v["modality"], v["count"]] for k, v in cross3["cross_dataset_pairs"].items()],
    ))
    parts.append('<p class="muted">Lưu ý: “không phát hiện mặt bằng Haar”, “RMS thấp” hay “nền nhiễu cao” là vấn đề chất lượng/điều kiện thu, '
                 'không phải file thiếu dữ liệu — không dùng các ngưỡng này để xóa mẫu.</p>')

    # 3.4 Phương án xử lý
    parts.append('<h3>3.4. Đề xuất phương án xử lý dữ liệu</h3>')
    parts.append(table(
        ["Bước", "Hành động", "Lý do", "Phạm vi áp dụng"],
        [[p["stage"], p["action"], p["reason"], p["scope"]] for p in section3["3_4_processing_plan"]],
    ))

    # 3.5 Tiền xử lý
    parts.append('<h3>3.5. Xác định phương pháp tiền xử lý phù hợp</h3>')
    parts.append(table(
        ["Modality", "Bước", "Thiết lập cụ thể", "Lý do", "Phạm vi fit"],
        [[p["modality"], p["stage"], p["setting"], p["reason"], p["fit_scope"]] for p in section3["3_5_preprocessing_spec"]],
    ))

    # 3.6 Chia tập
    parts.append('<h3>3.6. Chia tập Train / Validation / Test — tránh Data Leakage</h3>')
    split = section3["3_6_split"]
    pol = split["policy"]
    parts.append("<ul>"
                 f"<li><b>Train / Validation (80% / 20% từ bộ Train):</b> {html.escape(pol['train_validation'])}</li>"
                 f"<li><b>Test:</b> {html.escape(pol['test'])}</li>"
                 f"<li><b>Ngoại lệ audio:</b> {html.escape(pol['audio_exception'])}</li>"
                 f"<li><b>Giới hạn face:</b> {html.escape(pol['face_group_limit'])}</li>"
                 f"<li><b>Phạm vi fit:</b> {html.escape(pol['fit_scope'])} Seed/chiến lược: <code>{html.escape(pol['seed'])}</code></li>"
                 "</ul>")
    try:
        parts.append(f"<figure>{img_tag('12_split_distribution.png')}</figure>")
    except FileNotFoundError:
        pass
    split_rows = []
    for name, d in split["datasets"].items():
        split_rows.append([
            name, d["total"], f'{d["train"]:,} ({d["train_pct"]}%)',
            f'{d["validation"]:,} ({d["validation_pct"]}%)', f'{d["test"]:,} ({d["test_pct"]}%)',
            d["method"], d["groups_train"], d["groups_validation"], d["groups_test"],
        ])
    parts.append(table(
        ["Bộ dữ liệu", "Tổng", "Train", "Validation", "Test giữ nguyên", "Phương pháp chia", "Nhóm train", "Nhóm val", "Nhóm test"],
        split_rows,
    ))
    for name, d in split["datasets"].items():
        parts.append(f"<h4>{html.escape(name)} — phân bổ theo lớp</h4>")
        parts.append(table(
            ["Lớp", "Tổng", "Train", "Validation", "Test"],
            [[label, v["total"], v["train"], v["validation"], v["test"]] for label, v in d["per_label"].items()],
        ))
    aud = split["audits"]
    parts.append("<h4>Kiểm toán chống rò rỉ trên manifest</h4>")
    parts.append(table(
        ["Chỉ số kiểm toán", "Giá trị"],
        [[k, v] for k, v in aud.items()],
    ))
    parts.append(f'<p>{"<span class=\'badge ok\'>Manifest đạt kiểm toán: 0 overlap hash và 0 overlap actor giữa train/validation.</span>" if aud.get("all_checks_pass") else "<span class=\'badge bad\'>Manifest chưa đạt kiểm toán — cần kiểm tra lại.</span>"}</p>')
    parts.append('<p class="muted">File manifest: ' + ", ".join(f"<code>{html.escape(f)}</code>" for f in split["manifest_files"]) + "</p>")

    # 3.7 Kết luận khả năng huấn luyện
    parts.append('<h3>3.7. Báo cáo EDA và kết luận về khả năng sử dụng dữ liệu để huấn luyện mô hình</h3>')
    ready = section3["3_7_readiness"]
    parts.append(f'<p><span class="badge warn">{html.escape(ready["overall_verdict"])}</span></p>')
    parts.append(table(
        ["Bộ dữ liệu", "Kết luận sử dụng", "Toàn vẹn", "Phủ nhãn", "Mất cân bằng", "Cổng chất lượng", "Ghi chú metadata"],
        [[name, v["verdict"], v["integrity"], v["label_coverage"], v["balance"], v["quality_gate"], v["metadata_note"]]
         for name, v in ready["per_dataset"].items()],
    ))
    parts.append("<h4>Kết luận tổng hợp</h4><ul>")
    for c in ready["conclusions"]:
        parts.append(f"<li>{html.escape(c)}</li>")
    parts.append("</ul><h4>Điều kiện bắt buộc trước khi huấn luyện chính thức</h4><ul>")
    for c in ready["training_gates"]:
        parts.append(f"<li>{html.escape(c)}</li>")
    parts.append("</ul></section>")
    return "".join(parts)



def build_html(
    all_results: dict[str, Any],
    cross: dict[str, Any],
    conclusions: list[str],
    recommendations: list[str],
    section3: dict[str, Any] | None = None,
) -> str:
    image_results = {k: v for k, v in all_results.items() if v["modality"] == "image"}
    audio_results = {k: v for k, v in all_results.items() if v["modality"] == "audio"}

    parts: list[str] = []
    parts.append("""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo EDA — 4 bộ dữ liệu thô độc lập</title>
<style>
body{font-family:Arial,Segoe UI,sans-serif;margin:0;background:#f4f6f9;color:#1f2937;line-height:1.55}
.wrap{max-width:1280px;margin:auto;padding:24px}
header{background:linear-gradient(120deg,#1e3a8a,#2563eb);color:white;padding:28px 34px;border-radius:12px;margin-bottom:22px}
header h1{margin:0 0 6px;font-size:25px} header p{margin:0;opacity:.9;font-size:14px}
nav{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:22px}
nav a{background:white;border:1px solid #d1d5db;color:#1e40af;padding:7px 13px;border-radius:999px;text-decoration:none;font-size:13px;font-weight:bold}
section{background:white;border:1px solid #e5e7eb;border-radius:12px;padding:22px 26px;margin-bottom:20px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
h2{color:#1e3a8a;border-bottom:2px solid #dbeafe;padding-bottom:8px;margin-top:0;font-size:20px}
h3{color:#1d4ed8;font-size:16px;margin:22px 0 10px}
h4{color:#334155;font-size:14px;margin:16px 0 6px}
table{border-collapse:collapse;width:100%;margin:10px 0 16px;font-size:13px}
th,td{border:1px solid #e5e7eb;padding:7px 10px;text-align:right}
th{background:#eff6ff;color:#1e3a8a;text-align:center;font-weight:bold}
td:first-child{text-align:left;font-weight:600}
tr:nth-child(even) td{background:#f9fafb}
img{max-width:100%;height:auto;border:1px solid #e5e7eb;border-radius:8px;margin:8px 0;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:14px 0}
.card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px 15px}
.card .k{font-size:12px;color:#64748b;text-transform:uppercase;letter-spacing:.4px}
.card .v{font-size:22px;font-weight:bold;color:#1e3a8a}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:bold}
.ok{background:#dcfce7;color:#166534} .warn{background:#fef3c7;color:#92400e} .bad{background:#fee2e2;color:#991b1b}
ul{padding-left:22px} li{margin:6px 0}
.muted{color:#64748b;font-size:13px}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:12px}
/* Bảng thống kê phân vị dạng thẻ + thanh IQR */
.stat-panel{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin:14px 0 20px}
.stat-card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:14px 16px}
.stat-title{font-size:13px;font-weight:bold;color:#1e3a8a;margin-bottom:10px;display:flex;justify-content:space-between;align-items:center}
.stat-title .unit{font-weight:normal;color:#64748b;font-size:11px}
.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:12px}
.kpi{background:white;border:1px solid #e5e7eb;border-radius:7px;padding:7px 6px;text-align:center}
.kpi .lbl{font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.3px}
.kpi .val{font-size:15px;font-weight:bold;color:#1e293b;white-space:nowrap}
.kpi.med{background:#eff6ff;border-color:#bfdbfe} .kpi.med .val{color:#1d4ed8}
.iqr-wrap{position:relative;height:22px;display:flex;align-items:center}
.iqr-track{position:absolute;left:0;right:0;height:6px;background:#e2e8f0;border-radius:999px}
.iqr-box{position:absolute;height:6px;background:#93c5fd;border-radius:999px}
.iqr-min,.iqr-max{position:absolute;width:3px;height:12px;background:#94a3b8;border-radius:2px}
.iqr-med{position:absolute;width:4px;height:16px;background:#1d4ed8;border-radius:2px;top:3px}
.iqr-mean{position:absolute;width:3px;height:12px;background:#f59e0b;border-radius:2px;top:5px}
.iqr-legend{font-size:10px;color:#64748b;margin-top:2px}
.stat-detail{margin-top:10px;overflow-x:auto}
.stat-detail table{margin:0;font-size:11px}
.stat-detail th,.stat-detail td{padding:4px 6px}
.stat-detail summary{cursor:pointer;font-size:11px;color:#2563eb;font-weight:bold;user-select:none}
</style></head><body><div class="wrap">""")

    parts.append("""<header><h1>Báo cáo EDA dữ liệu thô — 4 bộ độc lập</h1>
<p>FER+ (face_train) · RAF-DB 7 lớp (face_test) · RAVDESS (audio_train) · TESS (audio_test) ·
Phát hiện khuôn mặt: Haar Cascade có sẵn trong repo (không dùng YuNet / mô hình tải về)</p></header>
<nav>
<a href="#tongquan">Tổng quan</a><a href="#img">1. Image EDA</a><a href="#aud">2. Audio EDA</a>
<a href="#cross">Kiểm tra rò rỉ liên bộ</a><a href="#muc3">3. Tổng hợp &amp; đánh giá chất lượng (3.1–3.7)</a><a href="#ketluan">4. Kết luận &amp; đề xuất</a>
</nav>""")

    # Tổng quan
    parts.append('<section id="tongquan"><h2>Tổng quan 4 bộ dữ liệu</h2>')
    overview_rows = []
    for name, r in all_results.items():
        overview_rows.append([
            name, "Ảnh" if r["modality"] == "image" else "Âm thanh",
            r["total_files"], len([c for c in r["label_counts"].values() if c > 0]),
            r["errors"]["broken_count"], r["errors"]["duplicate_excess"],
            r["imbalance"]["gini"], r["imbalance"]["normalized_entropy"],
            r["imbalance"]["max_min_ratio"], r["imbalance"]["severity"],
        ])
    parts.append(table(
        ["Bộ dữ liệu", "Modality", "Tổng mẫu", "Số lớp", "File lỗi", "Trùng lặp",
         "Gini", "Entropy chuẩn hóa", "Tỷ lệ max/min", "Mất cân bằng"],
        overview_rows,
    ))
    parts.append('<div class="grid">')
    for name, r in all_results.items():
        parts.append(
            f'<div class="card"><div class="k">{html.escape(name)}</div>'
            f'<div class="v">{r["total_files"]:,}</div>'
            f'<div class="muted">{r["imbalance"]["severity"]} · Gini {r["imbalance"]["gini"]:.3f}</div></div>'
        )
    parts.append("</div>")
    parts.append(f"<figure>{img_tag('01_label_distribution.png')}</figure>")
    parts.append(f"<figure>{img_tag('01b_audio_label_percentages.png')}</figure>")
    parts.append(f"<figure>{img_tag('02_imbalance.png')}</figure></section>")

    # 1. Image EDA
    parts.append('<section id="img"><h2>1. EDA dữ liệu hình ảnh (1.1 – 1.9)</h2>')
    for name, r in image_results.items():
        parts.append(f'<h3>{html.escape(name)} — {html.escape(r["path"])}</h3>')
        parts.append('<div class="grid">')
        for k, v in [
            ("Tổng số ảnh", r["total_files"]),
            ("Đọc được", r["total_files"] - r["errors"]["broken_count"]),
            ("Số lớp", len([c for c in r["label_counts"].values() if c > 0])),
            ("Độ phân giải duy nhất", r["resolution"]["unique"]),
            ("Phát hiện khuôn mặt", f'{r["face_detection"]["detected_rate"]}%'),
            ("Ảnh trùng lặp", r["errors"]["duplicate_excess"]),
        ]:
            parts.append(f'<div class="card"><div class="k">{k}</div><div class="v">{fmt_num(v)}</div></div>')
        parts.append("</div>")
        parts.append("<h4>1.1 / 1.7 / 1.9 · Phân phối nhãn &amp; mất cân bằng</h4>")
        parts.append(table(
            ["Lớp", "Số ảnh", "Tỷ lệ (%)"],
            [[f"{e} ({EMOTION_VI[e]})", r["label_counts"][e], r["label_percentages"][e]] for e in EMOTIONS],
        ))
        imb = r["imbalance"]
        parts.append(
            f'<p>Gini = <b>{imb["gini"]:.4f}</b>, Shannon entropy = {imb["shannon_entropy"]:.4f} '
            f'(chuẩn hóa {imb["normalized_entropy"]:.4f}), lớp nhiều nhất <b>{imb["max_class"]}</b>, '
            f'ít nhất <b>{imb["min_class"]}</b>, tỷ lệ max/min = <b>{imb["max_min_ratio"]}</b> '
            f'→ mức độ <span class="badge warn">{imb["severity"]}</span>. '
            f'Lớp ít mẫu (&lt; 25% lớp lớn nhất): {", ".join(r["small_classes"]) or "không có"}.</p>'
        )
        parts.append("<h4>1.2 · Định dạng ảnh</h4>")
        parts.append(table(
            ["Định dạng", "Số ảnh", "Tỷ lệ (%)"],
            [[k, v, r["format"]["percentages"][k]] for k, v in r["format"]["counts"].items()],
        ))
        if r["non_image_extensions"]:
            parts.append(f'<p class="muted">File không phải ảnh: {len(r["non_image_extensions"])}</p>')
        parts.append("<h4>1.3 · Kích thước &amp; tỷ lệ khung hình</h4>")
        parts.append(stat_panel([
            ("Chiều rộng", r["resolution"]["width"], "px"),
            ("Chiều cao", r["resolution"]["height"], "px"),
            ("Tỷ lệ khung hình", r["resolution"]["aspect_ratio"], "w/h"),
        ]))
        parts.append(table(["Nhóm tỷ lệ", "Số ảnh"], list(r["resolution"]["aspect_buckets"].items())))
        parts.append("<p><b>Top độ phân giải:</b> " + ", ".join(
            f"{k}: {v:,}" for k, v in list(r["resolution"]["top"].items())[:8]
        ) + f'</p><p class="muted">Ảnh xám: {r["resolution"]["grayscale_count"]:,} · '
        f'Ảnh màu: {r["resolution"]["color_count"]:,}</p>')
        parts.append("<h4>Chất lượng ảnh — phân phối chỉ số</h4>")
        parts.append(stat_panel([
            ("Độ sáng trung bình", r["quality"]["brightness_mean"], "0–255"),
            ("Độ tương phản (std)", r["quality"]["contrast_std"], "0–255"),
            ("Độ nét (Laplacian var)", r["quality"]["laplacian_var"], ""),
            ("Độ nhiễu (MAD sigma)", r["quality"]["noise_sigma"], ""),
        ]))
        parts.append("<h4>1.4 · Chất lượng ảnh</h4>")
        parts.append(table(
            ["Vấn đề", "Số ảnh", "Tỷ lệ (%)"],
            [
                ["Mờ (Laplacian var &lt; 50)", r["quality"]["counts"]["blurry"], r["quality"]["percentages"]["blurry"]],
                ["Nhiễu (MAD sigma &gt; 4)", r["quality"]["counts"]["noisy"], r["quality"]["percentages"]["noisy"]],
                ["Thiếu sáng (mean &lt; 60)", r["quality"]["counts"]["dark"], r["quality"]["percentages"]["dark"]],
                ["Quá sáng (mean &gt; 200)", r["quality"]["counts"]["bright"], r["quality"]["percentages"]["bright"]],
                ["Tương phản thấp (std &lt; 25)", r["quality"]["counts"]["low_contrast"], r["quality"]["percentages"]["low_contrast"]],
                ["Có ít nhất 1 vấn đề", r["quality"]["counts"]["any_issue"], r["quality"]["percentages"]["any_issue"]],
            ],
        ))
        parts.append("<h4>1.5 · Kiểm tra khuôn mặt (Haar Cascade)</h4>")
        fd = r["face_detection"]
        parts.append(
            f'<p>Phát hiện được <b>{fd["detected_count"]:,}/{r["total_files"] - r["errors"]["broken_count"]:,}</b> '
            f'ảnh ({fd["detected_rate"]}%). Phân bố số khuôn mặt/ảnh: '
            + ", ".join(f"{k}: {v:,}" for k, v in fd["count_distribution"].items()) + ".</p>"
        )
        parts.append("<h4>Vị trí &amp; kích thước khuôn mặt (tỷ lệ so với ảnh)</h4>")
        parts.append(stat_panel([
            ("Diện tích khuôn mặt", fd["face_area_ratio"], "tỷ lệ"),
            ("Tâm X", fd["face_center_x_ratio"], "0–1"),
            ("Tâm Y", fd["face_center_y_ratio"], "0–1"),
            ("Chiều rộng", fd["face_width_ratio"], "tỷ lệ"),
            ("Chiều cao", fd["face_height_ratio"], "tỷ lệ"),
        ]))
        parts.append("<h4>1.6 · Dữ liệu lỗi &amp; trùng lặp</h4>")
        parts.append(table(
            ["Loại lỗi", "Số lượng"],
            [
                ["Ảnh hỏng / không đọc được", r["errors"]["broken_count"]],
                ["Nhóm ảnh trùng lặp (SHA-256)", r["errors"]["duplicate_groups"]],
                ["Ảnh trùng dư", r["errors"]["duplicate_excess"]],
            ],
        ))
        if r["errors"]["samples"]:
            parts.append("<p class='muted'>Mẫu lỗi: " + html.escape(str(r["errors"]["samples"][:5])) + "</p>")
    parts.append("<h3>1.8 · Trực quan hóa hình ảnh</h3>")
    for fn in ["03_image_resolution.png", "04_image_quality.png", "05_face_detection.png", "06_image_samples.png"]:
        parts.append(f"<figure>{img_tag(fn)}</figure>")
    parts.append("</section>")

    # 2. Audio EDA
    parts.append('<section id="aud"><h2>2. EDA dữ liệu âm thanh (2.1 – 2.10)</h2>')
    for name, r in audio_results.items():
        parts.append(f'<h3>{html.escape(name)} — {html.escape(r["path"])}</h3>')
        parts.append('<div class="grid">')
        for k, v in [
            ("Tổng số file", r["total_files"]),
            ("Sample Rate chính", max(r["format"]["sample_rate_counts"].items(), key=lambda kv: kv[1])[0] + " Hz"),
            ("Kênh", max(r["format"]["channel_counts"].items(), key=lambda kv: kv[1])[0]),
            ("Bit depth", max(r["format"]["bit_depth_counts"].items(), key=lambda kv: kv[1])[0]),
            ("Thời lượng median", f'{r["duration"]["median"]} s'),
            ("File lỗi", r["errors"]["broken_count"]),
        ]:
            parts.append(f'<div class="card"><div class="k">{k}</div><div class="v">{fmt_num(v)}</div></div>')
        parts.append("</div>")
        parts.append("<h4>2.1 / 2.10 · Phân phối nhãn</h4>")
        parts.append(table(
            ["Lớp", "Số file", "Tỷ lệ (%)"],
            [[f"{e} ({EMOTION_VI[e]})", r["label_counts"][e], r["label_percentages"][e]] for e in EMOTIONS],
        ))
        imb = r["imbalance"]
        parts.append(
            f'<p>Gini = <b>{imb["gini"]:.4f}</b>, entropy chuẩn hóa = {imb["normalized_entropy"]:.4f}, '
            f'tỷ lệ max/min = <b>{imb["max_min_ratio"]}</b> → <span class="badge warn">{imb["severity"]}</span>.</p>'
        )
        parts.append("<h4>2.2 / 2.3 · Định dạng &amp; thông số âm thanh</h4>")
        parts.append(table(
            ["Tiêu chí", "Phân bố"],
            [
                ["Định dạng tệp", str(r["format"]["counts"])],
                ["Container", str(r["format"]["container_counts"])],
                ["Sample Rate (Hz)", str(r["format"]["sample_rate_counts"])],
                ["Số kênh", str(r["format"]["channel_counts"])],
                ["Bit depth", str(r["format"]["bit_depth_counts"])],
            ],
        ))
        parts.append("<h4>2.4 · Thời lượng</h4>")
        parts.append(stat_panel([("Thời lượng", r["duration"], "giây")]))
        parts.append("<h4>2.5 / 2.6 · Chất lượng &amp; khoảng lặng</h4>")
        parts.append(stat_panel([
            ("RMS Energy", r["quality"]["rms_dbfs"], "dBFS"),
            ("Nền nhiễu", r["quality"]["noise_floor_dbfs"], "dBFS"),
            ("Tỷ lệ khoảng lặng", r["quality"]["silence_ratio"], "0–1"),
            ("Đoạn im lặng dài nhất", r["quality"]["longest_silence_sec"], "giây"),
        ]))
        parts.append(table(
            ["Vấn đề", "Số file", "Tỷ lệ (%)"],
            [
                ["Méo / clipping", r["quality"]["counts"]["clipping"], r["quality"]["percentages"]["clipping"]],
                ["Nền nhiễu cao (&gt; -60 dBFS)", r["quality"]["counts"]["noisy"], r["quality"]["percentages"]["noisy"]],
                ["Âm lượng quá nhỏ (&lt; -40 dBFS)", r["quality"]["counts"]["too_quiet"], r["quality"]["percentages"]["too_quiet"]],
                ["Âm lượng quá lớn (&gt; -3 dBFS)", r["quality"]["counts"]["too_loud"], r["quality"]["percentages"]["too_loud"]],
                ["Im lặng &gt; 50%", r["quality"]["counts"]["high_silence"], r["quality"]["percentages"]["high_silence"]],
            ],
        ))
        parts.append("<h4>2.7 · Đặc trưng âm thanh</h4>")
        parts.append(stat_panel([
            ("Zero Crossing Rate", r["features"]["zcr"], ""),
            ("Spectral Centroid", r["features"]["spectral_centroid"], "Hz"),
            ("Pitch / F0", r["features"]["pitch_median"], "Hz"),
            ("Tỷ lệ khung có tiếng", r["features"]["voiced_ratio"], "0–1"),
        ]))
        parts.append("<p><b>MFCC trung bình (13 hệ số):</b> "
                     + ", ".join(f"{k}={v}" for k, v in r["features"]["mfcc_mean_per_coeff"].items()) + "</p>")
        parts.append("<h4>2.9 · Dữ liệu lỗi &amp; trùng lặp</h4>")
        parts.append(table(
            ["Loại lỗi", "Số lượng"],
            [
                ["File hỏng / không đọc được", r["errors"]["broken_count"]],
                ["Nhóm file trùng lặp (SHA-256)", r["errors"]["duplicate_groups"]],
                ["File trùng dư", r["errors"]["duplicate_excess"]],
            ],
        ))
    parts.append("<h3>2.8 · Trực quan hóa âm thanh</h3>")
    for fn in ["07_audio_duration.png", "08_audio_quality.png", "09_audio_features.png",
               "10_mfcc_heatmap.png", "11_audio_visualization.png"]:
        parts.append(f"<figure>{img_tag(fn)}</figure>")
    parts.append("</section>")

    # Kiểm tra rò rỉ liên bộ (phục vụ 3.3 và 3.6)
    parts.append('<section id="cross"><h2>Kiểm tra rò rỉ dữ liệu giữa 4 bộ (SHA-256)</h2>')
    parts.append(f'<p><span class="badge ok">{html.escape(cross["conclusion"])}</span></p>')
    parts.append(table(
        ["Cặp so sánh", "Modality", "Số file trùng hash"],
        [[k, v["modality"], v["count"]] for k, v in cross["pairs"].items()],
    ))
    parts.append('<p class="muted">Kiểm tra bằng SHA-256 nội dung tệp giữa các cặp bộ cùng modality. '
                 'Bộ ảnh và bộ âm thanh là nguồn khác nhau nên không có cặp ảnh + giọng nói cùng người; '
                 'điều này loại trừ khả năng late fusion theo danh tính người nói.</p></section>')

    # 3. Tổng hợp và đánh giá chất lượng dữ liệu (3.1 – 3.7)
    if section3 is not None:
        parts.append(build_section3_html(section3))

    # 4. Kết luận phụ trợ
    parts.append('<section id="ketluan"><h2>4. Kết luận &amp; đề xuất phụ trợ</h2><h3>Phát hiện chính</h3><ul>')
    for c in conclusions:
        parts.append(f"<li>{c}</li>")
    parts.append("</ul><h3>Đề xuất xử lý &amp; tiền xử lý (tóm tắt, chi tiết ở mục 3.4 – 3.5)</h3><ul>")
    for rec in recommendations:
        parts.append(f"<li>{rec}</li>")
    parts.append("""</ul>
<p class="muted">Ngưỡng chất lượng dùng trong báo cáo: Laplacian var &lt; 50 (mờ), MAD sigma &gt; 4 (nhiễu),
mean &lt; 60 / &gt; 200 (sáng), std &lt; 25 (tương phản thấp); âm thanh: khoảng lặng &lt; -40 dBFS,
RMS &lt; -40 / &gt; -3 dBFS, nền nhiễu &gt; -60 dBFS, clipping &gt; 0.1% mẫu.</p>
</section></div></body></html>""")
    return "".join(parts)


def write_outputs(
    all_results: dict[str, Any],
    records_map: dict[str, list[dict[str, Any]]],
    cross: dict[str, Any],
    plot_names: list[str],
    section3: dict[str, Any] | None = None,
) -> None:
    if section3 is None:
        section3 = build_section3_assessment(all_results, records_map, cross)
    conclusions = build_conclusions(all_results, cross)
    recommendations = build_recommendations()
    html_text = build_html(all_results, cross, conclusions, recommendations, section3=section3)
    (OUT / "report.html").write_text(html_text, encoding="utf-8")

    summary = {
        "generated_by": ["src/data/common.py", "src/data/image_eda.py", "src/data/audio_eda.py",
                         "src/data/plots.py", "src/data/summary_assessment.py", "src/data/report.py", "src/data/eda_raw.py"],
        "face_detector": "Haar Cascade (haarcascade_frontalface_default.xml)",
        "datasets": all_results,
        "cross_dataset_check": cross,
        "section3": section3,
        "conclusions": [re.sub(r"<[^>]+>", "", c) for c in conclusions],
        "recommendations": [re.sub(r"<[^>]+>", "", r) for r in recommendations],
        "plots": plot_names,
    }
    (OUT / "report_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
