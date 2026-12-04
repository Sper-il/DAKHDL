"""Vẽ biểu đồ PNG từ kết quả đánh giá (bước 3.1 — VISUALIZE).

Đặc tả: `docs/visualization.md`, `docs/plan_remaining.md` bước 3.1.

Nguyên tắc:
  - matplotlib với backend `Agg` — không cần GUI, chạy được trên server/headless.
  - Mọi hàm trả về `Path` của file PNG đã ghi, để `visualize_html` nhúng base64.
  - Không hardcode số lớp — suy từ kích thước ma trận hoặc tham số `num_classes`.

Hàm chính:
  - `plot_confusion_matrix(cm, labels, title)` — ma trận nhầm lẫn có số trong ô.
  - `plot_loss_curve(run_dir)` — đường cong loss train/val đọc từ `epochs.csv`.
  - `plot_per_class_f1(per_class, title)` — thanh ngang F1 từng lớp.
  - `plot_weight_curve(curve, title)` — đường cong accuracy/F1 theo trọng số fusion.
  - `render_all_plots(run_dir, metrics, ...)` — sinh toàn bộ ảnh cho 1 run.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # không cần GUI

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

__all__ = [
    "plot_confusion_matrix",
    "plot_loss_curve",
    "plot_per_class_f1",
    "plot_weight_curve",
    "render_all_plots",
]


# ----------------------------------------------------------------- tiện ích
def _chuan_hoa_labels(cm, labels, num_classes: int):
    """Trả về (ma_tran, nhan_lop) với đúng `num_classes` hàng/cột."""
    cm = np.asarray(cm, dtype=np.float64)
    n = int(num_classes or cm.shape[0])
    if cm.shape != (n, n):
        # Cắt/thêm về kích thước chuẩn (trường hợp checkpoint cũ khác số lớp)
        khung = np.zeros((n, n), dtype=np.float64)
        k = min(n, cm.shape[0])
        khung[:k, :k] = cm[:k, :k]
        cm = khung
    if labels is None:
        labels = [str(i) for i in range(n)]
    labels = list(labels)[:n]
    if len(labels) < n:
        labels += [str(i) for i in range(len(labels), n)]
    return cm, labels


def _luu(fig, duong_dan: Path) -> Path:
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(duong_dan, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


# ----------------------------------------------------------------- ma trận nhầm lẫn
def plot_confusion_matrix(cm, labels=None, title="Ma trận nhầm lẫn",
                          output_path=None, num_classes: int = None,
                          normalize: bool = True, cmap="Blues"):
    """Vẽ ma trận nhầm lẫn (hàng = nhãn thật, cột = nhãn dự đoán).

    - `normalize=True` -> dùng % theo từng hàng (dễ đọc khi mẫu lệch).
    - Ghi ra file và trả về `Path`; nếu `output_path=None` chỉ trả về `None`.
    """
    cm, labels = _chuan_hoa_labels(cm, labels, num_classes or len(labels or []))

    if normalize:
        tong_hang = cm.sum(axis=1, keepdims=True)
        ma_tran = np.divide(cm, tong_hang, out=np.zeros_like(cm), where=tong_hang > 0)
        dinh_dang = "0%"
    else:
        ma_tran = cm
        dinh_dang = ".0f"

    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6.0, n * 0.85), max(5.0, n * 0.75)))
    hinh = ax.imshow(ma_tran, cmap=cmap, vmin=0, vmax=(1.0 if normalize else None))

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    # Số trong ô — tương phản chữ theo độ sáng nền
    for i in range(n):
        for j in range(n):
            gia_tri = ma_tran[i, j]
            if normalize:
                chuoi = f"{gia_tri * 100:.0f}%"
            else:
                chuoi = f"{int(gia_tri)}"
            if gia_tri < 0.005 and normalize:
                continue
            mau_chu = "white" if gia_tri > 0.55 else "#222222"
            ax.text(j, i, chuoi, ha="center", va="center", fontsize=8, color=mau_chu)

    if normalize:
        fig.colorbar(hinh, ax=ax, fraction=0.046, pad=0.04, label="Tỉ lệ theo hàng (%)")
    else:
        fig.colorbar(hinh, ax=ax, fraction=0.046, pad=0.04, label="Số mẫu")

    if output_path is None:
        plt.close(fig)
        return None
    return _luu(fig, Path(output_path))


# ----------------------------------------------------------------- đường cong loss
def _doc_epochs_csv(run_dir: Path):
    """Đọc `epochs.csv` -> list[dict] (rỗng nếu không có file)."""
    duong_dan = Path(run_dir) / "epochs.csv"
    if not duong_dan.is_file():
        return []
    with open(duong_dan, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _lay_so(cot, dong, *tu_khoa):
    """Đọc 1 cột số từ dict, chấp nhận tên khác nhau (vd `train_loss` / `loss_train`)."""
    if cot in dong and dong[cot] not in ("", None):
        try:
            return float(dong[cot])
        except (TypeError, ValueError):
            return None
    for k, v in dong.items():
        k_lower = k.lower()
        if all(t in k_lower for t in tu_khoa):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def plot_loss_curve(run_dir, output_path=None, title="Đường cong loss train/val"):
    """Vẽ loss train/val (và val F1 nếu có) từ `epochs.csv`.

    Trả về `Path` file PNG, hoặc `None` nếu không có dữ liệu để vẽ.
    """
    dong = _doc_epochs_csv(Path(run_dir))
    if not dong:
        return None

    epoch = []
    loss_train, loss_val, f1_val = [], [], []
    for i, d in enumerate(dong, 1):
        e = _lay_so("epoch", d, "epoch")
        epoch.append(int(e) if e is not None else i)
        loss_train.append(_lay_so("train_loss", d, "train", "loss"))
        loss_val.append(_lay_so("val_loss", d, "val", "loss"))
        f1_val.append(_lay_so("val_macro_f1", d, "val", "f1"))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if any(v is not None for v in loss_train):
        ax.plot(epoch, loss_train, label="Train loss", linewidth=1.8, color="#2b6cb0")
    if any(v is not None for v in loss_val):
        ax.plot(epoch, loss_val, label="Val loss", linewidth=1.8, color="#c53030")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.legend(frameon=False)

    # Vẽ F1 trên trục phải nếu có
    if any(v is not None for v in f1_val):
        ax2 = ax.twinx()
        ax2.plot(epoch, f1_val, label="Val macro-F1", linewidth=1.5,
                 color="#2f855a", linestyle="--")
        ax2.set_ylabel("Val macro-F1", color="#2f855a")
        ax2.set_ylim(0, 1.0)
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, frameon=False, loc="best")

    if output_path is None:
        plt.close(fig)
        return None
    return _luu(fig, Path(output_path))


# ----------------------------------------------------------------- F1 từng lớp
def plot_per_class_f1(per_class, title="F1 từng lớp", output_path=None,
                      metric="f1", class_names_vi=None):
    """Vẽ thanh ngang F1 (hoặc precision/recall) từng lớp.

    `per_class` là list dict với các khoá `class`, `precision`, `recall`, `f1`, `support`.
    """
    if not per_class:
        return None

    nhan = [d.get("class", str(i)) for i, d in enumerate(per_class)]
    gia_tri = [float(d.get(metric, 0.0) or 0.0) for d in per_class]
    if class_names_vi and len(class_names_vi) == len(nhan):
        nhan_hien_thi = [f"{a} ({b})" for a, b in zip(nhan, class_names_vi)]
    else:
        nhan_hien_thi = nhan

    vi_tri = np.arange(len(gia_tri))
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(gia_tri) + 1.2)))
    mau = ["#2f855a" if g >= 0.7 else ("#d69e2e" if g >= 0.5 else "#c53030") for g in gia_tri]
    ax.barh(vi_tri, gia_tri, color=mau)
    ax.set_yticks(vi_tri)
    ax.set_yticklabels(nhan_hien_thi, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(metric.replace("_", " ").upper())
    ax.set_title(title, fontsize=13)
    ax.grid(axis="x", alpha=0.3, linewidth=0.6)

    for i, g in enumerate(gia_tri):
        ax.text(min(g + 0.015, 0.98), i, f"{g:.3f}", va="center", fontsize=8)

    if output_path is None:
        plt.close(fig)
        return None
    return _luu(fig, Path(output_path))


# ----------------------------------------------------------------- đường cong trọng số fusion
def plot_weight_curve(curve, title="Hiệu năng fusion theo trọng số w_face",
                      output_path=None):
    """Vẽ accuracy + F1 theo `w_face` từ `weight_curve` trong `metrics.json`.

    `curve` là list dict với khoá `w_face`, `accuracy`, `f1_macro`.
    """
    if not curve:
        return None

    w = [float(d["w_face"]) for d in curve]
    acc = [float(d.get("accuracy", 0.0)) for d in curve]
    f1 = [float(d.get("f1_macro", 0.0)) for d in curve]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(w, acc, marker="o", linewidth=1.8, label="Accuracy", color="#2b6cb0")
    ax.plot(w, f1, marker="s", linewidth=1.8, label="Macro-F1", color="#c53030")
    ax.set_xlabel("w_face (trọng số nhánh mặt)")
    ax.set_ylabel("Giá trị")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(sorted(set(w)))
    ax.set_title(title, fontsize=13)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.legend(frameon=False)

    if output_path is None:
        plt.close(fig)
        return None
    return _luu(fig, Path(output_path))


# ----------------------------------------------------------------- render tất cả
def render_all_plots(run_dir, metrics: dict, class_names=None, class_names_vi=None,
                     num_classes: int = None) -> dict:
    """Sinh toàn bộ ảnh PNG cho 1 run. Trả dict {tên_plot: Path}.

    - `confusion_{face,audio,fusion}.png` — ma trận nhầm lẫn từng nhánh.
    - `loss_curve.png` — đường cong loss (nếu có `epochs.csv`).
    - `per_class_f1_{face,audio,fusion}.png` — F1 từng lớp.
    - `weight_curve.png` — đường cong trọng số fusion (nếu có).
    """
    run_dir = Path(run_dir)
    thu_muc_plots = run_dir / "plots"
    thu_muc_plots.mkdir(parents=True, exist_ok=True)
    ket_qua: dict[str, Path] = {}

    nhan_en = list(class_names or [])
    nhan_vi = list(class_names_vi or [])
    so_lop = int(num_classes or metrics.get("num_classes") or 0) or None

    # ---- ma trận nhầm lẫn từng nhánh
    for ten_nhanh in ("face", "audio"):
        res = (metrics.get("branches") or {}).get(ten_nhanh) or {}
        cm = res.get("confusion_matrix")
        if not cm:
            continue
        duong_dan = plot_confusion_matrix(
            cm, nhan_en or None, f"Ma trận nhầm lẫn — nhánh {ten_nhanh}",
            output_path=thu_muc_plots / f"confusion_{ten_nhanh}.png",
            num_classes=so_lop)
        if duong_dan:
            ket_qua[f"confusion_{ten_nhanh}"] = duong_dan

    fusion = metrics.get("fusion") or {}
    if fusion.get("confusion_matrix"):
        duong_dan = plot_confusion_matrix(
            fusion["confusion_matrix"], nhan_en or None,
            f"Ma trận nhầm lẫn — fusion (w_face={fusion.get('w_face')})",
            output_path=thu_muc_plots / "confusion_fusion.png", num_classes=so_lop)
        if duong_dan:
            ket_qua["confusion_fusion"] = duong_dan

    # ---- đường cong loss
    duong_dan = plot_loss_curve(run_dir, output_path=thu_muc_plots / "loss_curve.png")
    if duong_dan:
        ket_qua["loss_curve"] = duong_dan

    # ---- F1 từng lớp
    for ten_nhanh in ("face", "audio"):
        res = (metrics.get("branches") or {}).get(ten_nhanh) or {}
        duong_dan = plot_per_class_f1(
            res.get("per_class") or [], f"F1 từng lớp — nhánh {ten_nhanh}",
            output_path=thu_muc_plots / f"per_class_f1_{ten_nhanh}.png",
            class_names_vi=nhan_vi or None)
        if duong_dan:
            ket_qua[f"per_class_f1_{ten_nhanh}"] = duong_dan

    if fusion.get("per_class"):
        duong_dan = plot_per_class_f1(
            fusion["per_class"], "F1 từng lớp — fusion",
            output_path=thu_muc_plots / "per_class_f1_fusion.png",
            class_names_vi=nhan_vi or None)
        if duong_dan:
            ket_qua["per_class_f1_fusion"] = duong_dan

    # ---- đường cong trọng số fusion
    duong_dan = plot_weight_curve(fusion.get("weight_curve") or [],
                                  output_path=thu_muc_plots / "weight_curve.png")
    if duong_dan:
        ket_qua["weight_curve"] = duong_dan

    return ket_qua


# ----------------------------------------------------------------- CLI
def _main(argv=None) -> int:
    """CLI: `python -m src.evaluation.visualize --run-dir results/runs/<ts>`.

    Sinh toàn bộ PNG vào `<run_dir>/plots/` rồi render `report.html` offline.
    """
    import argparse
    import json

    ap = argparse.ArgumentParser(
        prog="python -m src.evaluation.visualize",
        description="Sinh biểu đồ PNG + report.html từ metrics.json của 1 run.")
    ap.add_argument("--run-dir", required=True,
                    help="thư mục run chứa metrics.json (ví dụ results/runs/20261115-1900)")
    ap.add_argument("--template", default=None, help="đường dẫn template HTML tuỳ chọn")
    ap.add_argument("--no-html", action="store_true", help="chỉ sinh PNG, không render HTML")
    ap.add_argument("--project", default=None, help="tên dự án hiển thị trong báo cáo")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    metrics_file = run_dir / "metrics.json"
    if not metrics_file.is_file():
        metrics_file = run_dir / "results.json"
    if not metrics_file.is_file():
        print(f"[viz] Không tìm thấy metrics.json/results.json trong {run_dir}")
        return 1
    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    plots = render_all_plots(run_dir, metrics,
                             class_names=metrics.get("class_names"),
                             class_names_vi=metrics.get("class_names_vi"),
                             num_classes=metrics.get("num_classes"))
    for ten, duong_dan in sorted(plots.items()):
        print(f"[viz] {ten}: {duong_dan}")
    if not plots:
        print("[viz] Warning: không sinh được ảnh nào (thiếu dữ liệu trong metrics.json).")

    if not args.no_html:
        from .visualize_html import build_report
        out = build_report(run_dir, template_path=args.template,
                           project=args.project, metrics=metrics)
        print(f"[viz] report.html: {out}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(_main())

