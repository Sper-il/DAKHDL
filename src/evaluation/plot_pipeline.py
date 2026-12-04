"""Sinh hình luồng xử lý dữ liệu — nhánh tiếng (Audio CNN).

Hình khớp 100% với code:
  src/data/mel.py · src/data/split.py · src/data/make_processed.py ·
  src/data/audio_dataset.py · src/data/transforms.py · src/models/architectures.py

Chạy:
    python -m src.evaluation.plot_pipeline
    python -m src.evaluation.plot_pipeline --branch face
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---- Bảng màu (dùng chung cho cả 2 nhánh) ----
C = {
    "raw_bg": "#FFF7E6", "raw_bd": "#D69E2E", "raw_tx": "#975A16",
    "proc_bg": "#EEF6FF", "proc_bd": "#2B6CB0", "proc_tx": "#1A4A80",
    "ok_bg": "#E8F5EC", "ok_bd": "#2F855A", "ok_tx": "#276749",
    "aug_bg": "#FDF0F5", "aug_bd": "#B83280", "aug_tx": "#97266D",
    "split_bg": "#F0F4F8", "split_bd": "#4A5568", "split_tx": "#2D3748",
    "cnn_bg": "#E6E0F8", "cnn_bd": "#6B46C1", "cnn_tx": "#553C9A",
    "head_bg": "#FCE7F3", "head_bd": "#B83280", "head_tx": "#97266D",
    "arrow": "#52606D", "warn": "#975A16", "muted": "#718096",
}


def _box(ax, x, y, w, h, title, lines, bg, bd, tx, fs_title=11.5, fs_body=9.2,
         italic_last=False, title_color=None):
    """Vẽ một hộp bo góc + tiêu đề + các dòng chữ."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=1.5, edgecolor=bd, facecolor=bg, zorder=2,
    ))
    ax.text(x + w / 2, y + h - 0.026, title, ha="center", va="top",
            fontsize=fs_title, fontweight="bold", color=title_color or tx, zorder=3)
    n = len(lines)
    step = 0.030
    y0 = y + h - 0.058
    for i, ln in enumerate(lines):
        yy = y0 - i * step
        bold = ln.startswith("**")
        txt = ln.replace("**", "")
        ax.text(x + w / 2, yy, txt, ha="center", va="top", fontsize=fs_body,
                color=tx, zorder=3,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if (italic_last and i == n - 1) else "normal")
    return y


def _arrow(ax, p1, p2, color=None, rad=0.0, lw=1.8):
    color = color or C["arrow"]
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=14, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))


def draw_audio(out_path: Path, dpi: int = 200):
    """Vẽ luồng xử lý dữ liệu nhánh tiếng."""
    fig, ax = plt.subplots(figsize=(13.2, 10.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.01)

    # ============ HÀNG 1: nguồn -> chuẩn hoá -> log-mel -> cache ============
    b1 = (0.01, 0.885, 0.20, 0.088)
    b2 = (0.245, 0.885, 0.225, 0.088)
    b3 = (0.505, 0.885, 0.245, 0.088)
    b4 = (0.785, 0.885, 0.205, 0.088)

    _box(ax, *b1, "data.7z — Nguồn WAV",
         ["RAVDESS · CREMA-D · ASVP-ESD", "21.109 mẫu · 3 nguồn · 7 lớp",
          "WAV gốc, SR khác nhau"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], italic_last=True)
    _box(ax, *b2, "Chuẩn hoá WAV",
         ["Resample → 16.000 Hz · mono", "Cắt / pad về đúng 4,0 giây",
          "mel.py: wav_sang_mel_128()"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b3, "Log-Mel dB — nguồn sự thật duy nhất",
         ["n_fft=2048 · hop=512 · n_mels=128",
          "power_to_db(ref=max, top_db=80) → [-80,0] dB",
          "mel.py: chuan_hoa_mel_128()"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b4, "Cache .npy (128×128)",
         ["data/processed/audio/{split}/",
          "+ audio_{split}_proc.csv",
          "cột mel_path → train nhanh"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], italic_last=True)

    for x in (0.212, 0.472, 0.752):
        _arrow(ax, (x, 0.929), (x + 0.031, 0.929))

    # ============ HÀNG 2: split ============
    sp = (0.245, 0.735, 0.505, 0.092)
    _box(ax, *sp, "Chia split — seed 42 · tỉ lệ 70 / 15 / 15",
         ["Âm thanh: chia **theo SPEAKER** → không rò rỉ giọng nói train/val/test",
          "make_face_splits (stratify label) · make_audio_splits (theo speaker)",
          "split.py: SEED = 42"],
         C["split_bg"], C["split_bd"], C["split_tx"], italic_last=True)
    _arrow(ax, (0.885, 0.885), (0.885, 0.845), rad=0.0)
    _arrow(ax, (0.885, 0.845), (0.762, 0.845))
    _arrow(ax, (0.50, 0.885), (0.50, 0.829))

    # ============ HÀNG 3: augment + chuẩn hoá ============
    au = (0.145, 0.578, 0.325, 0.108)
    zs = (0.530, 0.578, 0.325, 0.108)
    _box(ax, *au, "Augment — CHỈ dùng cho TRAIN",
         ["SpecAugment: freq_mask ≤ 24 hàng · time_mask ≤ 32 cột",
          "Che ngẫu nhiên bằng giá trị trung bình của mel",
          "transforms.py: spec_augment(time_mask=32, freq_mask=24)"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)
    _box(ax, *zs, "Chuẩn hoá z-score PER-SAMPLE",
         ["(mel − mean) / std — tính riêng từng mẫu",
          "mean, std lấy từ chính mẫu đó (không dùng thống kê tập)",
          "audio_dataset.py:76-77 (_load_mel)"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)
    _arrow(ax, (0.50, 0.735), (0.50, 0.705), rad=0.0)
    _arrow(ax, (0.50, 0.705), (0.31, 0.705))
    _arrow(ax, (0.31, 0.705), (0.31, 0.686))
    _arrow(ax, (0.472, 0.632), (0.528, 0.632))

    ax.text(0.307, 0.560, "⚠ rủi ro rò rỉ thống kê rất nhẹ — cần nêu rõ trong báo cáo",
            ha="center", va="top", fontsize=8.2, color=C["warn"], style="italic")

    # ============ HÀNG 4: DataLoader ============
    dl = (0.145, 0.455, 0.71, 0.068)
    _box(ax, *dl, "DataLoader → batch [B, 1, 128, 128] · label [B]   (B = 64)",
         ["dataloaders.py: build_audio_loader · num_workers=4 · persistent_workers · prefetch_factor=4 · pin_memory",
          "Đầu ra: tensor mel đã chuẩn hoá + nhãn 0–6"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=11.0,
         fs_body=8.8, italic_last=True)
    _arrow(ax, (0.307, 0.578), (0.307, 0.525))
    _arrow(ax, (0.692, 0.578), (0.692, 0.525))

    # ============ HÀNG 5: mô hình ============
    ax.add_patch(FancyBboxPatch(
        (0.055, 0.145), 0.89, 0.285, boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=1.8, edgecolor=C["split_bd"], facecolor="#FAFCFF",
        linestyle=(0, (6, 4)), zorder=1,
    ))
    ax.text(0.075, 0.412, "Audio CNN — 4 khối  (Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool) + Global Avg Pool",
            ha="left", va="top", fontsize=11.2, fontweight="bold", color=C["split_tx"], zorder=3)
    ax.text(0.925, 0.412, "train từ đầu · không pretrained", ha="right", va="top",
            fontsize=8.8, color=C["muted"], style="italic", zorder=3)

    blocks = [
        ("Khối 0", "1 → 32 kênh", "128×128 → 64×64"),
        ("Khối 1", "32 → 64 kênh", "64×64 → 32×32"),
        ("Khối 2", "64 → 128 kênh", "32×32 → 16×16"),
        ("Khối 3", "128 → 256 kênh", "16×16 → 8×8"),
    ]
    x0, bw, gap = 0.078, 0.115, 0.018
    for i, (t, c, s) in enumerate(blocks):
        bx = x0 + i * (bw + gap)
        _box(ax, bx, 0.295, bw, 0.088, t, [c, s], C["cnn_bg"], C["cnn_bd"],
             C["cnn_tx"], fs_title=10.5, fs_body=9.0)
        if i < len(blocks) - 1:
            _arrow(ax, (bx + bw, 0.339), (bx + bw + gap, 0.339), color=C["cnn_bd"], lw=1.6)

    gx = x0 + 4 * (bw + gap)
    _box(ax, gx, 0.295, 0.105, 0.088, "GAP", ["AvgPool 1×1", "256×1×1"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=10.5, fs_body=9.0)

    hx = 0.775
    _box(ax, hx, 0.295, 0.145, 0.088, "Head",
         ["Dropout 0,45", "FC 256→128→7"],
         C["head_bg"], C["head_bd"], C["head_tx"], fs_title=10.5, fs_body=9.0)
    _arrow(ax, (gx + 0.105, 0.339), (hx, 0.339), color=C["head_bd"], lw=1.6)

    # ============ HÀNG 6: output + loss ============
    _box(ax, 0.215, 0.055, 0.245, 0.058, "Softmax → 7 lớp cảm xúc",
         ["angry · disgust · fear · happy · sad · surprise · neutral"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], fs_title=11.0, fs_body=8.6)
    _arrow(ax, (0.50, 0.455), (0.50, 0.435))
    _arrow(ax, (0.50, 0.435), (0.337, 0.435))
    _arrow(ax, (0.337, 0.435), (0.337, 0.115))

    _box(ax, 0.615, 0.052, 0.315, 0.064, "CrossEntropyLoss (class_weight=inv_sqrt)",
         ["AdamW · lr 0,001 · wd 0,001 · label_smoothing 0,1",
          "CosineAnnealingLR (warmup 3) · 60 epoch · patience 12"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], fs_title=10.5, fs_body=8.8)
    _arrow(ax, (0.460, 0.084), (0.612, 0.084), color=C["raw_bd"], lw=1.6)

    ax.text(0.01, 0.028,
            "Nguồn: mel.py (D-19) · split.py (seed 42, theo speaker) · make_processed.py · "
            "audio_dataset.py (z-score per-sample) · transforms.py (SpecAugment) · architectures.py (AudioCNN)",
            ha="left", va="bottom", fontsize=7.6, color=C["muted"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def draw_face(out_path: Path, dpi: int = 200):
    """Vẽ luồng xử lý dữ liệu nhánh mặt (ResNet-18)."""
    fig, ax = plt.subplots(figsize=(13.2, 8.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.01)

    b1 = (0.01, 0.845, 0.205, 0.095)
    b2 = (0.255, 0.845, 0.215, 0.095)
    b3 = (0.510, 0.845, 0.235, 0.095)
    b4 = (0.785, 0.845, 0.205, 0.095)

    _box(ax, *b1, "data.7z — Nguồn ảnh",
         ["FER2013 gốc (CSV pixels) hoặc PNG 48×48",
          "Tập cân bằng 10k · 7 lớp",
          "Ảnh xám 48×48"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], italic_last=True)
    _box(ax, *b2, "Chuẩn hoá ảnh",
         ["convert('L') → ảnh xám · resize 48×48",
          "ToTensor() → [0,1]",
          "Normalize([0.5],[0.5]) → [-1,1]"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b3, "Augment — CHỈ cho TRAIN",
         ["HorizontalFlip(p=0.5) · ShiftScaleRotate(p=0.5)",
          "RandomBrightnessContrast(p=0.3)",
          "transforms.py: TrainFaceTransform (Albumentations)"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)
    _box(ax, *b4, "Cache PNG",
         ["data/processed/face/{split}/",
          "train_00000_label0.png",
          "face_{split}.csv cột filepath"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], italic_last=True)

    for x in (0.217, 0.472, 0.747):
        _arrow(ax, (x, 0.892), (x + 0.036, 0.892))

    sp = (0.255, 0.665, 0.49, 0.088)
    _box(ax, *sp, "Chia split — seed 42 · tỉ lệ 70 / 15 / 15",
         ["make_face_splits: stratify theo **label**",
          "FER2013 gốc dùng sẵn cột Usage (Training/PublicTest/PrivateTest)",
          "split.py: SEED = 42"],
         C["split_bg"], C["split_bd"], C["split_tx"], italic_last=True)
    _arrow(ax, (0.50, 0.845), (0.50, 0.757))

    dl = (0.20, 0.535, 0.60, 0.062)
    _box(ax, *dl, "DataLoader → batch [B, 1, 48, 48] · label [B]   (B = 128)",
         ["dataloaders.py: build_face_loader · num_workers=4 · persistent_workers · prefetch_factor=4"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=11.0, fs_body=8.8)
    _arrow(ax, (0.50, 0.665), (0.50, 0.600))

    ax.add_patch(FancyBboxPatch(
        (0.055, 0.115), 0.89, 0.335, boxstyle="round,pad=0.008,rounding_size=0.012",
        linewidth=1.8, edgecolor=C["split_bd"], facecolor="#FAFCFF",
        linestyle=(0, (6, 4)), zorder=1,
    ))
    ax.text(0.075, 0.432, "FaceCNN — ResNet-18 (1 kênh)  +  nội suy song tuyến 48×48 → 96×96",
            ha="left", va="top", fontsize=11.2, fontweight="bold", color=C["split_tx"], zorder=3)
    ax.text(0.925, 0.432, "pretrained ImageNet (conv1 3→1 kênh, khởi tạo = trung bình RGB)",
            ha="right", va="top", fontsize=8.6, color=C["muted"], style="italic", zorder=3)

    steps = [
        ("Input", "[1, 48, 48]", "nội suy → 96×96"),
        ("conv1 + BN + ReLU", "64 kênh", "stride 2 → 48×48"),
        ("maxpool", "—", "48×48 → 24×24"),
        ("layer1–layer4", "64→256", "24×24 → 3×3"),
        ("avgpool + flatten", "512", "→ [B, 512]"),
        ("Dropout + FC", "512 → 7", "dropout 0,35"),
    ]
    x0, bw, gap = 0.078, 0.128, 0.017
    for i, (t, c, s) in enumerate(steps):
        bx = x0 + i * (bw + gap)
        _box(ax, bx, 0.275, bw, 0.095, t, [c, s], C["cnn_bg"], C["cnn_bd"],
             C["cnn_tx"], fs_title=9.6, fs_body=8.8)
        if i < len(steps) - 1:
            _arrow(ax, (bx + bw, 0.322), (bx + bw + gap, 0.322), color=C["cnn_bd"], lw=1.6)

    _box(ax, 0.30, 0.175, 0.30, 0.062, "Softmax → 7 lớp cảm xúc",
         ["angry · disgust · fear · happy · sad · surprise · neutral"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], fs_title=11.0, fs_body=8.6)
    _arrow(ax, (0.50, 0.535), (0.50, 0.515))
    _arrow(ax, (0.50, 0.515), (0.45, 0.515))
    _arrow(ax, (0.45, 0.515), (0.45, 0.240))

    _box(ax, 0.655, 0.170, 0.285, 0.070, "CrossEntropyLoss (class_weight=none)",
         ["AdamW · lr 0,0001 · wd 0,0005 · label_smoothing 0,1",
          "CosineAnnealingLR (warmup 3) · 20 epoch · patience 10"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], fs_title=10.5, fs_body=8.8)
    _arrow(ax, (0.60, 0.206), (0.652, 0.206), color=C["raw_bd"], lw=1.6)

    ax.text(0.01, 0.045,
            "Nguồn: split.py · make_processed.py (process_face) · face_dataset.py · "
            "transforms.py (TrainFaceTransform) · architectures.py (FaceCNN) · configs/face.yaml",
            ha="left", va="bottom", fontsize=7.6, color=C["muted"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Sinh hình luồng xử lý dữ liệu")
    ap.add_argument("--branch", choices=["audio", "face", "both"], default="both")
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    made = []
    if args.branch in ("audio", "both"):
        made.append(draw_audio(out_dir / "data_pipeline_audio.png", args.dpi))
    if args.branch in ("face", "both"):
        made.append(draw_face(out_dir / "data_pipeline_face.png", args.dpi))
    for p in made:
        print(f"[plot_pipeline] da sinh {p}")


if __name__ == "__main__":
    main()
