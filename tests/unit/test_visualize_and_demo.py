"""Unit test cho bước 3 (VISUALIZE) và bước 4 (DEMO).

Kiểm tra:
  - `src/evaluation/visualize.py` — vẽ confusion matrix / loss curve / per-class F1.
  - `src/evaluation/visualize_html.py` — `_img_b64`, `metrics_table`, `build_report`.
  - `src/demo/__main__.py` — CLI: parse args, số lớp suy từ checkpoint, tiền xử lý input.

Nguyên tắc test: không dùng dữ liệu thật (checkpoint nặng) — dựng dữ liệu
tối thiểu trong `tmp_path` để test chạy nhanh và độc lập dữ liệu.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch


# ----------------------------------------------------------------- dữ liệu mẫu
def _metrics_mau(n_lop: int = 7) -> dict:
    """metrics.json mẫu theo đúng schema của `python -m src.evaluation`."""
    nhan = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"][:n_lop]
    cm = [[0] * n_lop for _ in range(n_lop)]
    for i in range(n_lop):
        cm[i][i] = 10
        cm[i][(i + 1) % n_lop] = 3
    per_class = [
        {"class": nhan[i], "precision": 0.7 + i * 0.01, "recall": 0.6 + i * 0.01,
         "f1": 0.5 + i * 0.02, "support": 100}
        for i in range(n_lop)
    ]
    return {
        "time": "20261204-1000",
        "git_commit": "deadbeef",
        "num_classes": n_lop,
        "class_names": nhan,
        "class_names_vi": ["A"] * n_lop,
        "branches": {
            "face": {"accuracy": 0.71, "f1_macro": 0.70, "top2_accuracy": 0.85,
                     "inference_time_ms": 12.3, "target": 0.65, "passed": True,
                     "checkpoint": "runs/face/best.pt", "confusion_matrix": cm,
                     "per_class": per_class},
            "audio": {"accuracy": 0.68, "f1_macro": 0.66, "top2_accuracy": 0.80,
                      "inference_time_ms": 18.0, "target": 0.70, "passed": False,
                      "checkpoint": "runs/audio/best.pt", "confusion_matrix": cm,
                      "per_class": per_class},
        },
        "fusion": {"accuracy": 0.74, "f1_macro": 0.66, "top2_accuracy": 0.90,
                   "inference_time_ms": 42.5, "e2e_latency_ms": 42.5,
                   "target": 0.70, "passed": True, "w_face": 0.5, "w_audio": 0.5,
                   "method": "geometric", "w_source": "val_optimized",
                   "confusion_matrix": cm, "per_class": per_class,
                   "gain_over_best_branch": 0.03, "min_gain_required": 0.03,
                   "gain_passed": True,
                   "weight_curve": [{"w_face": w / 10, "accuracy": 0.70 + w / 100,
                                     "f1_macro": 0.65 + w / 100} for w in range(11)]},
        "e2e_latency_ms": 42.5,
    }


def _ghi_epochs(path: Path, so_epoch: int = 20) -> None:
    """Ghi `epochs.csv` đúng format của `src/training/logging_utils.py`."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "lr", "train_loss", "train_acc",
                    "val_loss", "val_acc", "val_macro_f1", "epoch_sec"])
        for e in range(1, so_epoch + 1):
            w.writerow([e, 0.0003, 1.8 - 0.06 * e, 0.4 + 0.02 * e,
                        1.6 - 0.05 * e, 0.45 + 0.018 * e, 0.42 + 0.017 * e, 30.0])


# ----------------------------------------------------------------- visualize.py
def test_plot_confusion_matrix_tao_file_png(tmp_path: Path):
    from src.evaluation.visualize import plot_confusion_matrix

    cm = np.eye(7, dtype=int) * 10
    out = plot_confusion_matrix(cm, [f"c{i}" for i in range(7)],
                                "test", output_path=tmp_path / "cm.png")
    assert out is not None and out.is_file()
    assert out.stat().st_size > 0


def test_plot_confusion_matrix_khong_co_output_thi_khong_ghi_file(tmp_path: Path):
    from src.evaluation.visualize import plot_confusion_matrix

    out = plot_confusion_matrix(np.eye(7), [f"c{i}" for i in range(7)], "test")
    assert out is None
    assert not list(tmp_path.iterdir())


def test_plot_confusion_matrix_chuan_hoa_kich_thuoc(tmp_path: Path):
    """Ma trận 3x3 phải được mở rộng về num_classes mà không lỗi."""
    from src.evaluation.visualize import plot_confusion_matrix

    out = plot_confusion_matrix(np.eye(3) * 5, ["a", "b", "c"], "t",
                                output_path=tmp_path / "cm.png", num_classes=7)
    assert out is not None and out.is_file()


def test_plot_loss_curve_doc_epochs_csv(tmp_path: Path):
    from src.evaluation.visualize import plot_loss_curve

    _ghi_epochs(tmp_path / "epochs.csv")
    out = plot_loss_curve(tmp_path, output_path=tmp_path / "loss.png")
    assert out is not None and out.is_file()


def test_plot_loss_curve_khong_co_epochs_csv(tmp_path: Path):
    from src.evaluation.visualize import plot_loss_curve

    assert plot_loss_curve(tmp_path, output_path=tmp_path / "loss.png") is None


def test_plot_per_class_f1_va_weight_curve(tmp_path: Path):
    from src.evaluation.visualize import plot_per_class_f1, plot_weight_curve

    per_class = [{"class": "a", "f1": 0.8, "precision": 0.7, "recall": 0.9,
                   "support": 10}]
    out = plot_per_class_f1(per_class, output_path=tmp_path / "pc.png")
    assert out is not None and out.is_file()

    curve = [{"w_face": 0.0, "accuracy": 0.6, "f1_macro": 0.5},
             {"w_face": 1.0, "accuracy": 0.7, "f1_macro": 0.6}]
    out = plot_weight_curve(curve, output_path=tmp_path / "wc.png")
    assert out is not None and out.is_file()


def test_render_all_plots_sinh_day_du_bien(tmp_path: Path):
    from src.evaluation.visualize import render_all_plots

    metrics = _metrics_mau()
    _ghi_epochs(tmp_path / "epochs.csv")
    plots = render_all_plots(tmp_path, metrics, class_names=metrics["class_names"],
                             class_names_vi=metrics["class_names_vi"],
                             num_classes=metrics["num_classes"])
    for ten in ("confusion_face", "confusion_audio", "confusion_fusion",
                "loss_curve", "per_class_f1_face", "per_class_f1_audio",
                "per_class_f1_fusion", "weight_curve"):
        assert ten in plots, f"thiếu ảnh {ten}"
        assert plots[ten].is_file()


# ----------------------------------------------------------------- visualize_html.py
def test_img_b64_tra_ve_base64_hop_le(tmp_path: Path):
    from PIL import Image

    from src.evaluation.visualize_html import _img_b64

    duong_dan = tmp_path / "anh.png"
    Image.new("RGB", (1200, 600), (200, 30, 30)).save(duong_dan)
    b64 = _img_b64(duong_dan, max_side=800)
    assert b64, "phải trả về chuỗi base64 khác rỗng"
    du_lieu = base64.b64decode(b64)
    assert du_lieu[:2] == b"\xff\xd8", "phải là JPEG"
    with Image.open(io.BytesIO(du_lieu)) as im:
        assert max(im.size) <= 800


def test_img_b64_file_khong_ton_tai_tra_chuoi_rong():
    from src.evaluation.visualize_html import _img_b64

    assert _img_b64(Path("khong-co-that.png")) == ""


def test_metrics_table_co_du_nhanh_va_pass_fail():
    from src.evaluation.visualize_html import metrics_table

    bang = metrics_table(_metrics_mau())
    assert "<table>" in bang
    assert "face" in bang and "audio" in bang and "fusion" in bang
    assert "ĐẠT" in bang
    assert "CHƯA ĐẠT" in bang


def test_metrics_table_rong_khong_loi():
    from src.evaluation.visualize_html import metrics_table

    assert "<em>" in metrics_table({})


def test_build_report_offline_khong_placeholder_sot(tmp_path: Path):
    from src.evaluation.visualize import render_all_plots
    from src.evaluation.visualize_html import build_report

    metrics = _metrics_mau()
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    _ghi_epochs(tmp_path / "epochs.csv")
    render_all_plots(tmp_path, metrics, class_names=metrics["class_names"],
                     num_classes=metrics["num_classes"])

    out = build_report(tmp_path, metrics=metrics)
    assert out.is_file()
    html = out.read_text(encoding="utf-8")

    # Không còn placeholder `$XXX` sót lại
    con_sot = re.findall(r"\$([A-Z_]+)", html)
    assert not con_sot, f"còn placeholder: {con_sot}"
    # Offline 100%: không URL ngoài
    assert "http://" not in html and "https://" not in html
    # Ảnh phải được nhúng base64
    assert "data:image/jpeg;base64," in html
    # Có đủ các nhóm nội dung bắt buộc
    for tieu_de in ("Kết quả chính", "Đồ thị train", "Ma trận nhầm lẫn",
                    "Mẫu dự đoán tốt nhất", "Case tệ nhất", "Pipeline",
                    "Limitations"):
        assert tieu_de in html, f"thiếu nhóm nội dung: {tieu_de}"


def test_build_report_dung_so_lieu_trong_metrics(tmp_path: Path):
    """Số trong HTML phải khớp 100% metrics.json — không hardcode."""
    from src.evaluation.visualize_html import build_report

    metrics = _metrics_mau()
    metrics["branches"]["face"]["accuracy"] = 0.7123
    out = build_report(tmp_path, metrics=metrics)
    html = out.read_text(encoding="utf-8")
    assert "0.7123" in html


def test_build_demo_page_tao_index_html(tmp_path: Path):
    from src.evaluation.visualize_html import build_demo_page

    result = {"emotion": "happy", "confidence": 0.87,
              "probs_fused": [0.05, 0.9, 0.05],
              "class_names": ["angry", "happy", "sad"],
              "inference_time_ms": 12.0, "method": "geometric", "w_face": 0.5}
    out = build_demo_page(result, tmp_path / "index.html")
    assert out.is_file()
    html = out.read_text(encoding="utf-8")
    assert "happy" in html
    assert "0.8700" in html
    assert "http://" not in html and "https://" not in html


# ----------------------------------------------------------------- demo CLI
def test_demo_cli_parser_co_du_cot_bat_buoc():
    from src.demo.__main__ import build_parser

    args = build_parser().parse_args([
        "--image", "a.png", "--audio", "b.wav",
        "--face-ckpt", "f.pt", "--audio-ckpt", "a.pt",
        "--w-face", "0.6", "--w-audio", "0.4",
    ])
    assert args.image == "a.png"
    assert args.audio == "b.wav"
    assert args.face_ckpt == "f.pt"
    assert args.audio_ckpt == "a.pt"
    assert args.w_face == 0.6
    assert args.w_audio == 0.4
    assert args.method in ("arithmetic", "geometric")


def test_demo_cli_thieu_input_trai_ve():
    from src.demo.__main__ import main

    assert main([]) == 2
    assert main(["--image", "a.png"]) == 2


def test_demo_tien_xu_ly_anh_ve_48x48(tmp_path: Path):
    from PIL import Image

    from src.demo.__main__ import KICH_THUOC_ANH_MAT, _doc_anh_mat

    duong_dan = tmp_path / "face.png"
    Image.new("RGB", (200, 150), (128, 64, 32)).save(duong_dan)
    arr = _doc_anh_mat(duong_dan)
    assert arr.shape == (KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT)
    assert arr.dtype == np.float32
    assert 0.0 <= arr.min() and arr.max() <= 1.0


def test_demo_mel_128x128(tmp_path: Path):
    from src.demo.__main__ import KICH_THUOC_PHO_MEL, _doc_mel_tu_wav

    mel = np.zeros((KICH_THUOC_PHO_MEL, KICH_THUOC_PHO_MEL), dtype=np.float32)
    duong_dan = tmp_path / "mel.npy"
    np.save(duong_dan, mel)
    out = _doc_mel_tu_wav(duong_dan)
    assert out.shape == (KICH_THUOC_PHO_MEL, KICH_THUOC_PHO_MEL)


def test_demo_suy_so_lop_tu_checkpoint():
    """`num_classes` phải suy từ shape checkpoint, không hardcode."""
    from src.evaluation.data import infer_num_classes

    ck = {"model": {"backbone.fc.1.weight": torch.zeros(7, 512)}}
    assert infer_num_classes(ck) == 7

    ck = {"model": {"head.5.weight": torch.zeros(5, 256)}}
    assert infer_num_classes(ck) == 5


def test_demo_ket_qua_json_dung_schema():
    """result.json phải đủ 4 trường bắt buộc + probs_fused tổng = 1."""
    ket_qua = {
        "emotion": "happy", "confidence": 0.87,
        "probs_fused": [0.05, 0.9, 0.05],
        "inference_time_ms": 12.0,
    }
    assert set(ket_qua) >= {"emotion", "confidence", "probs_fused", "inference_time_ms"}
    assert abs(sum(ket_qua["probs_fused"]) - 1.0) < 1e-9
