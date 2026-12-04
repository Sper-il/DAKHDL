"""Sinh hình luồng xử lý dữ liệu — 2 nhánh (mặt / tiếng).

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


def _box(ax, x, y, w, h, title, lines, bg, bd, tx, fs_title=11.0, fs_body=8.8,
         italic_last=False, title_color=None, pad_top=0.026, lh=0.029):
    """Vẽ hộp bo góc + tiêu đề + các dòng chữ.

    Text luôn nằm trong hộp: tiêu đề neo ở mép trên, các dòng cách đều nhau,
    và chiều cao hộp phải đủ chứa hết (`lh` = khoảng cách dòng).
    """
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.010",
        linewidth=1.5, edgecolor=bd, facecolor=bg, zorder=2,
    ))
    # Tiêu đề: neo ở mép trên, lùi xuống `pad_top`
    ax.text(x + w / 2, y + h - pad_top, title, ha="center", va="top",
            fontsize=fs_title, fontweight="bold", color=title_color or tx, zorder=3)

    if not lines:
        return
    # Các dòng: bắt đầu ngay dưới tiêu đề, mỗi dòng cách nhau `lh`
    y_first = y + h - pad_top - 0.030
    for i, ln in enumerate(lines):
        yy = y_first - i * lh
        bold = ln.startswith("**")
        txt = ln.replace("**", "")
        ax.text(x + w / 2, yy, txt, ha="center", va="top", fontsize=fs_body,
                color=tx, zorder=3,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if (italic_last and i == len(lines) - 1) else "normal")


def _arrow(ax, p1, p2, color=None, rad=0.0, lw=1.8):
    """Mũi tên (vẽ dưới nội dung nên không đè chữ)."""
    color = color or C["arrow"]
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=13, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))


def _v_arrow(ax, x, y_from, y_to, color=None, lw=1.8):
    """Mũi tên dọc."""
    _arrow(ax, (x, y_from), (x, y_to), color=color, lw=lw)


def draw_audio(out_path: Path, dpi: int = 200):
    """Vẽ luồng xử lý dữ liệu nhánh tiếng."""
    fig, ax = plt.subplots(figsize=(13.2, 10.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.subplots_adjust(left=0.012, right=0.988, top=0.982, bottom=0.015)

    # ================= HÀNG 1: nguồn → chuẩn hoá → log-mel → cache =================
    R1 = 0.878  # mép trên hàng 1
    H1 = 0.098  # chiều cao hộp hàng 1
    b1 = (0.012, R1 - H1, 0.198, H1)
    b2 = (0.243, R1 - H1, 0.222, H1)
    b3 = (0.498, R1 - H1, 0.250, H1)
    b4 = (0.781, R1 - H1, 0.207, H1)

    _box(ax, *b1, "data.7z — Nguồn WAV",
         ["RAVDESS · CREMA-D · ASVP-ESD", "21.109 mẫu · 3 nguồn · 7 lớp",
          "WAV gốc, SR khác nhau"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], italic_last=True)
    _box(ax, *b2, "Chuẩn hoá WAV",
         ["Resample → 16.000 Hz · mono", "Cắt / pad về đúng 4,0 giây",
          "mel.py: wav_sang_mel_128()"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b3, "Log-Mel dB",
         ["n_fft=2048 · hop=512 · n_mels=128",
          "power_to_db(ref=max, top_db=80)",
          "→ [-80, 0] dB · mel.py"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b4, "Cache .npy 128×128",
         ["data/processed/audio/{split}/",
          "+ audio_{split}_proc.csv",
          "cột mel_path → train nhanh"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], italic_last=True)

    y_mid1 = R1 - H1 / 2
    for x in (0.212, 0.467, 0.750):
        _arrow(ax, (x, y_mid1), (x + 0.029, y_mid1))

    # ================= HÀNG 2: split =================
    R2 = 0.740
    H2 = 0.100
    sp = (0.243, R2 - H2, 0.505, H2)
    _box(ax, *sp, "Chia split — seed 42 · tỉ lệ 70 / 15 / 15",
         ["Âm thanh: chia **theo SPEAKER** → không rò rỉ giọng nói",
          "make_face_splits (stratify label) · make_audio_splits (speaker)",
          "split.py: SEED = 42"],
         C["split_bg"], C["split_bd"], C["split_tx"], italic_last=True)

    # Mũi tên: cache → split (đi vòng bên phải, không cắt qua text)
    _arrow(ax, (0.884, R1 - H1), (0.884, R2 + 0.012))
    _arrow(ax, (0.884, R2 + 0.012), (0.752, R2 + 0.012))
    # Mũi tên: log-mel → split (đi xuống giữa, dưới hộp log-mel)
    _v_arrow(ax, 0.623, R1 - H1, R2 + H2 + 0.010)

    # ================= HÀNG 3: augment + chuẩn hoá =================
    R3 = 0.612
    H3 = 0.104
    au = (0.118, R3 - H3, 0.352, H3)
    zs = (0.530, R3 - H3, 0.352, H3)
    _box(ax, *au, "Augment — CHỈ dùng cho TRAIN",
         ["SpecAugment: freq_mask ≤ 24 hàng · time_mask ≤ 32 cột",
          "Che ngẫu nhiên bằng giá trị trung bình của mel",
          "transforms.py: spec_augment(time_mask=32, freq_mask=24)"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)
    _box(ax, *zs, "Chuẩn hoá z-score PER-SAMPLE",
         ["(mel − mean) / std — tính riêng từng mẫu",
          "mean, std lấy từ chính mẫu đó, không dùng thống kê tập",
          "audio_dataset.py:76-77 (_load_mel)"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)

    # split → augment (đi xuống bên trái, không cắt text / không cắt ô cảnh báo)
    _v_arrow(ax, 0.360, R2 - H2, R3 + H3 + 0.010)
    # augment → z-score (nằm giữa 2 hộp, dưới mép phải hộp augment)
    _arrow(ax, (0.472, R3 - H3 / 2), (0.526, R3 - H3 / 2), color=C["aug_bd"], lw=1.6)

    # Cảnh báo đặt RIÊNG bên phải hộp z-score, không chồng lên hộp,
    # không nằm trên đường mũi tên split → augment (x = 0,360)
    ax.text(0.988, R3 - H3 - 0.010,
            "⚠ z-score per-sample → rò rỉ thống kê rất nhẹ; cần nêu rõ trong báo cáo",
            ha="right", va="top", fontsize=7.8, color=C["warn"], style="italic", zorder=3)

    # ================= HÀNG 4: DataLoader =================
    R4 = 0.448
    H4 = 0.064
    dl = (0.118, R4 - H4, 0.764, H4)
    _box(ax, *dl, "DataLoader → batch [B, 1, 128, 128] · label [B]   (B = 64)",
         ["dataloaders.py: build_audio_loader · num_workers=4 · persistent_workers · prefetch_factor=4 · pin_memory"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=10.6, fs_body=8.4)

    _v_arrow(ax, 0.294, R3 - H3, R4 + H4 + 0.010)
    _v_arrow(ax, 0.706, R3 - H3, R4 + H4 + 0.010)

    # ================= HÀNG 5: mô hình =================
    MB_TOP, MB_BOT = 0.398, 0.168
    ax.add_patch(FancyBboxPatch(
        (0.012, MB_BOT), 0.976, MB_TOP - MB_BOT,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        linewidth=1.8, edgecolor=C["split_bd"], facecolor="#FAFCFF",
        linestyle=(0, (6, 4)), zorder=1,
    ))
    ax.text(0.030, MB_TOP - 0.022,
            "Audio CNN — 4 khối  (Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool) + Global Avg Pool",
            ha="left", va="top", fontsize=10.2, fontweight="bold",
            color=C["split_tx"], zorder=3)
    ax.text(0.970, MB_TOP - 0.022, "train từ đầu · không pretrained",
            ha="right", va="top", fontsize=8.2, color=C["muted"], style="italic", zorder=3)

    blocks = [
        ("Khối 0", "1 → 32 kênh", "128×128 → 64×64"),
        ("Khối 1", "32 → 64 kênh", "64×64 → 32×32"),
        ("Khối 2", "64 → 128 kênh", "32×32 → 16×16"),
        ("Khối 3", "128 → 256 kênh", "16×16 → 8×8"),
    ]
    BW, GAP = 0.108, 0.016
    x0 = 0.034
    y_blk, h_blk = 0.268, 0.096
    for i, (t, c, s) in enumerate(blocks):
        bx = x0 + i * (BW + GAP)
        _box(ax, bx, y_blk, BW, h_blk, t, [c, s], C["cnn_bg"], C["cnn_bd"],
             C["cnn_tx"], fs_title=10.0, fs_body=8.6, pad_top=0.022, lh=0.028)
        if i < len(blocks) - 1:
            _arrow(ax, (bx + BW, y_blk + h_blk / 2), (bx + BW + GAP, y_blk + h_blk / 2),
                   color=C["cnn_bd"], lw=1.6)

    gx = x0 + 4 * (BW + GAP)
    _box(ax, gx, y_blk, 0.100, h_blk, "GAP", ["AvgPool 1×1", "256×1×1"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=10.0, fs_body=8.6,
         pad_top=0.022, lh=0.028)
    _arrow(ax, (gx + 0.100, y_blk + h_blk / 2), (gx + 0.114, y_blk + h_blk / 2),
           color=C["cnn_bd"], lw=1.6)

    hx = gx + 0.128
    _box(ax, hx, y_blk, 0.132, h_blk, "Head",
         ["Dropout 0,45", "FC 256→128→7"],
         C["head_bg"], C["head_bd"], C["head_tx"], fs_title=10.0, fs_body=8.6,
         pad_top=0.022, lh=0.028)

    # ================= HÀNG 6: output + loss =================
    R6 = 0.112
    H6 = 0.064
    _box(ax, 0.235, R6 - H6, 0.290, H6, "Softmax → 7 lớp cảm xúc",
         ["angry · disgust · fear · happy · sad · surprise · neutral"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], fs_title=10.4, fs_body=8.2,
         pad_top=0.021, lh=0.026)

    _box(ax, 0.560, R6 - H6 - 0.006, 0.428, 0.082, "CrossEntropyLoss (class_weight=inv_sqrt)",
         ["AdamW · lr 0,001 · wd 0,001 · label_smoothing 0,1",
          "CosineAnnealingLR (warmup 3) · 60 epoch · patience 12"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], fs_title=10.0, fs_body=8.4,
         pad_top=0.020, lh=0.026)

    # Mũi tên: DataLoader → mô hình (đi xuống mép trên khung mô hình)
    _v_arrow(ax, 0.320, R4 - H4, MB_TOP - 0.002)
    # Mũi tên: Head → Softmax (đi xuống dọc bên phải khối CNN, không cắt hộp nào)
    x_out = hx + 0.066
    x_sm = 0.235 + 0.290 / 2          # tâm ô Softmax
    _v_arrow(ax, x_out, y_blk, MB_BOT - 0.010, color=C["head_bd"], lw=1.6)
    _arrow(ax, (x_out, MB_BOT - 0.010), (x_sm, MB_BOT - 0.010), color=C["head_bd"], lw=1.6)
    _v_arrow(ax, x_sm, MB_BOT - 0.010, R6 + 0.002)
    # Mũi tên: Softmax → Loss
    _arrow(ax, (0.235 + 0.290, R6 - H6 / 2), (0.556, R6 - H6 / 2), color=C["raw_bd"], lw=1.6)

    # Chú thích nguồn: đặt ở góc trái, dưới hẳn các ô (không đè lên ô nào)
    ax.text(0.012, 0.008,
            "Nguồn: mel.py (D-19) · split.py (seed 42, theo speaker) · make_processed.py · "
            "audio_dataset.py (z-score per-sample) · transforms.py (SpecAugment) · architectures.py (AudioCNN)",
            ha="left", va="bottom", fontsize=6.6, color=C["muted"], zorder=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def draw_face(out_path: Path, dpi: int = 200):
    """Vẽ luồng xử lý dữ liệu nhánh mặt (ResNet-18)."""
    fig, ax = plt.subplots(figsize=(13.2, 8.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.subplots_adjust(left=0.012, right=0.988, top=0.982, bottom=0.015)

    # ================= HÀNG 1 =================
    R1 = 0.855
    H1 = 0.100
    b1 = (0.012, R1 - H1, 0.205, H1)
    b2 = (0.250, R1 - H1, 0.215, H1)
    b3 = (0.498, R1 - H1, 0.240, H1)
    b4 = (0.771, R1 - H1, 0.217, H1)

    _box(ax, *b1, "data.7z — Nguồn ảnh",
         ["FER2013 gốc (CSV pixels) hoặc PNG 48×48",
          "Tập cân bằng 10k · 7 lớp", "Ảnh xám 48×48"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], italic_last=True)
    _box(ax, *b2, "Chuẩn hoá ảnh",
         ["convert('L') → ảnh xám · resize 48×48",
          "ToTensor() → [0,1]",
          "Normalize([0.5],[0.5]) → [-1,1]"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], italic_last=True)
    _box(ax, *b3, "Augment — CHỈ cho TRAIN",
         ["HorizontalFlip(p=0.5) · ShiftScaleRotate(p=0.5)",
          "RandomBrightnessContrast(p=0.3)",
          "transforms.py: TrainFaceTransform"],
         C["aug_bg"], C["aug_bd"], C["aug_tx"], italic_last=True)
    _box(ax, *b4, "Cache PNG",
         ["data/processed/face/{split}/",
          "train_00000_label0.png",
          "face_{split}.csv cột filepath"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], italic_last=True)

    y_mid1 = R1 - H1 / 2
    for x in (0.219, 0.467, 0.740):
        _arrow(ax, (x, y_mid1), (x + 0.029, y_mid1))

    # ================= HÀNG 2: split =================
    R2 = 0.698
    H2 = 0.102
    sp = (0.250, R2 - H2, 0.488, H2)
    _box(ax, *sp, "Chia split — seed 42 · tỉ lệ 70 / 15 / 15",
         ["make_face_splits: stratify theo **label**",
          "FER2013 gốc dùng sẵn cột Usage (Training/PublicTest/PrivateTest)",
          "split.py: SEED = 42"],
         C["split_bg"], C["split_bd"], C["split_tx"], italic_last=True)

    _v_arrow(ax, 0.618, R1 - H1, R2 + H2 + 0.010)

    # ================= HÀNG 3: DataLoader =================
    R3 = 0.556
    H3 = 0.072
    dl = (0.150, R3 - H3, 0.700, H3)
    _box(ax, *dl, "DataLoader → batch [B, 1, 48, 48] · label [B]   (B = 128)",
         ["dataloaders.py: build_face_loader · num_workers=4 · persistent_workers · prefetch_factor=4"],
         C["proc_bg"], C["proc_bd"], C["proc_tx"], fs_title=10.4, fs_body=8.4,
         pad_top=0.021, lh=0.026)

    _v_arrow(ax, 0.494, R2 - H2, R3 + H3 + 0.010)

    # ================= HÀNG 4: mô hình =================
    MB_TOP, MB_BOT = 0.528, 0.204
    ax.add_patch(FancyBboxPatch(
        (0.012, MB_BOT), 0.976, MB_TOP - MB_BOT,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        linewidth=1.8, edgecolor=C["split_bd"], facecolor="#FAFCFF",
        linestyle=(0, (6, 4)), zorder=1,
    ))
    ax.text(0.030, MB_TOP - 0.022,
            "FaceCNN — ResNet-18 (1 kênh)  +  nội suy song tuyến 48×48 → 96×96",
            ha="left", va="top", fontsize=10.2, fontweight="bold",
            color=C["split_tx"], zorder=3)
    ax.text(0.970, MB_TOP - 0.022, "pretrained ImageNet (conv1 3→1 kênh)",
            ha="right", va="top", fontsize=8.2, color=C["muted"], style="italic", zorder=3)

    steps = [
        ("Input", "[1, 48, 48]", "nội suy → 96×96"),
        ("conv1 + BN + ReLU", "64 kênh", "stride 2 → 48×48"),
        ("maxpool", "—", "48×48 → 24×24"),
        ("layer1–layer4", "64→256", "24×24 → 3×3"),
        ("avgpool + flatten", "512", "→ [B, 512]"),
        ("Dropout + FC", "512 → 7", "dropout 0,35"),
    ]
    BW, GAP = 0.142, 0.014
    x0 = 0.034
    y_blk, h_blk = 0.316, 0.098
    for i, (t, c, s) in enumerate(steps):
        bx = x0 + i * (BW + GAP)
        _box(ax, bx, y_blk, BW, h_blk, t, [c, s], C["cnn_bg"], C["cnn_bd"],
             C["cnn_tx"], fs_title=9.4, fs_body=8.6, pad_top=0.022, lh=0.028)
        if i < len(steps) - 1:
            _arrow(ax, (bx + BW, y_blk + h_blk / 2), (bx + BW + GAP, y_blk + h_blk / 2),
                   color=C["cnn_bd"], lw=1.6)

    # ================= HÀNG 5: output + loss =================
    R5 = 0.120
    H5 = 0.062
    _box(ax, 0.290, R5 - H5, 0.290, H5, "Softmax → 7 lớp cảm xúc",
         ["angry · disgust · fear · happy · sad · surprise · neutral"],
         C["ok_bg"], C["ok_bd"], C["ok_tx"], fs_title=10.4, fs_body=8.2,
         pad_top=0.021, lh=0.026)

    _box(ax, 0.620, R5 - H5 - 0.004, 0.368, 0.092, "CrossEntropyLoss (class_weight=none)",
         ["AdamW · lr 0,0001 · wd 0,0005 · label_smoothing 0,1",
          "CosineAnnealingLR (warmup 3) · 20 epoch · patience 10"],
         C["raw_bg"], C["raw_bd"], C["raw_tx"], fs_title=10.0, fs_body=8.4,
         pad_top=0.020, lh=0.026)

    _v_arrow(ax, 0.494, R3 - H3, MB_TOP - 0.002)
    # Mũi tên: khối cuối (Dropout + FC) → Softmax, đi xuống từ khe giữa
    # 'layer1–layer4' và 'avgpool' để không cắt qua ô nào
    x_gap = x0 + 3 * (BW + GAP) + BW + GAP / 2
    x_sm = 0.290 + 0.290 / 2          # tâm ô Softmax
    _v_arrow(ax, x_gap, y_blk - 0.010, MB_BOT - 0.010, color=C["cnn_bd"], lw=1.6)
    _arrow(ax, (x_gap, MB_BOT - 0.010), (x_sm, MB_BOT - 0.010), color=C["cnn_bd"], lw=1.6)
    _v_arrow(ax, x_sm, MB_BOT - 0.010, R5 + H5 + 0.002)
    _arrow(ax, (0.290 + 0.290, R5 - H5 / 2), (0.616, R5 - H5 / 2), color=C["raw_bd"], lw=1.6)

    ax.text(0.012, 0.008,
            "Nguồn: split.py · make_processed.py (process_face) · face_dataset.py · "
            "transforms.py (TrainFaceTransform) · architectures.py (FaceCNN) · configs/face.yaml",
            ha="left", va="bottom", fontsize=6.8, color=C["muted"], zorder=3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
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
