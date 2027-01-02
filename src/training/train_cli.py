"""CLI huấn luyện Bước 6: baseline + train cho từng nhánh.

Mặc định đã áp dụng các cải thiện chống overfitting:
- Face: 60 epoch tối đa, patience 15, đóng băng backbone 2 epoch đầu,
  LR backbone 3e-5 so với LR head 3e-4, Mixup/CutMix, EMA 0,995.
- Audio: 60 epoch tối đa, patience 15, SpecAugment trên log-mel,
  EMA 0,995, checkpoint chọn theo F1 đã làm mượt với min_delta=0,002.
Augmentation chỉ áp dụng cho split train. Chạy đầy đủ (máy có GPU / Colab):
    python -m src.training.train_cli --branch both

Chỉ làm baseline (đa số lớp + model chưa train ở epoch 0), không train:
    python -m src.training.train_cli --branch both --baseline-only

Kiểm tra nhanh bằng smoke run (chỉ vài batch/epoch;
limit nên là bội số của 7 để mẫu phân tầng cân bằng đều các lớp):
    python -m src.training.train_cli --branch audio --epochs 1 \
        --train-limit 70 --val-limit 70 --out-dir results/training/smoke_step6

Mặc định mỗi nhánh train tối đa 60 epoch (hoặc override bằng
--epochs/--face-epochs/--audio-epochs), ghi history.csv + biểu đồ
training_curves.png + checkpoint best.pt/best_ema.pt/last.pt vào
<out-dir>/<branch>/. Checkpoint chọn theo macro-F1 Validation đã làm mượt,
xét cả trọng số thô và EMA; không dùng Test.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from ..data.common import EMOTIONS, ROOT
from ..data.datasets.audio_dataset import AudioDataset
from ..data.datasets.dataloaders import audio_loader, face_loader
from ..data.datasets.face_dataset import FaceDataset
from ..data.preprocess.config import LABEL_TO_INDEX
from ..models import build_audio_model, build_face_model
from .metrics import majority_baseline_metrics
from .trainer import evaluate_loader, train_branch


def sampler_len(loader: DataLoader) -> int:
    """Số mẫu mỗi epoch theo sampler hiện tại (bao gồm sampler cân bằng)."""
    sampler = getattr(loader, "sampler", None)
    if sampler is not None:
        try:
            return int(len(sampler))
        except TypeError:
            pass
    return int(len(loader.dataset))


def _maybe_limit(loader: DataLoader, limit: int, seed: int) -> DataLoader:
    """Giới hạn số mẫu cho smoke run; limit<=0 giữ nguyên loader đầy đủ.

    Index trong data/processed được sắp theo nhãn, nên lấy ``limit`` mẫu đầu
    sẽ chỉ chứa một lớp (ví dụ toàn ``angry``) và làm baseline/smoke sai lệch.
    Vì vậy phải lấy mẫu phân tầng theo nhãn, xáo trộn có seed rồi xen kẽ các lớp.
    """
    if limit <= 0 or limit >= len(loader.dataset):
        return loader
    base_dataset = loader.dataset.dataset if isinstance(loader.dataset, Subset) else loader.dataset
    indices_all = list(loader.dataset.indices) if isinstance(loader.dataset, Subset) else list(range(len(loader.dataset)))
    records = getattr(base_dataset, "records", None)
    generator = torch.Generator().manual_seed(seed)
    if records is not None and len(records) == len(indices_all):
        by_label: dict[str, list[int]] = {}
        for pos, idx in enumerate(indices_all):
            by_label.setdefault(records[idx]["label"], []).append(idx)
        labels_sorted = sorted(by_label)
        num_classes = len(labels_sorted)
        quota = {label: limit // num_classes for label in labels_sorted}
        for label in labels_sorted[: limit % num_classes]:
            quota[label] += 1
        picked_by_label: dict[str, list[int]] = {}
        for label in labels_sorted:
            candidates = list(by_label[label])
            order = torch.randperm(len(candidates), generator=generator).tolist()
            picked_by_label[label] = [candidates[i] for i in order[: quota[label]]]
        picked: list[int] = []
        max_picked = max((len(v) for v in picked_by_label.values()), default=0)
        for rank in range(max_picked):
            for label in labels_sorted:
                values = picked_by_label[label]
                if rank < len(values):
                    picked.append(values[rank])
    else:
        order = torch.randperm(len(indices_all), generator=generator).tolist()
        picked = [indices_all[i] for i in order[:limit]]
    subset = Subset(base_dataset, picked[:limit])
    shuffle = isinstance(loader.sampler, torch.utils.data.RandomSampler) or hasattr(
        loader.sampler, "class_targets"
    )
    return DataLoader(
        subset,
        batch_size=loader.batch_size or 32,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=torch.Generator().manual_seed(seed),
    )


def _records_of(dataset) -> list[dict]:
    """Danh sách records thực tế của dataset, tôn trọng Subset dùng cho smoke run."""
    if isinstance(dataset, Subset):
        base_records = _records_of(dataset.dataset)
        return [base_records[i] for i in dataset.indices]
    return list(dataset.records)


def _train_label_indices(dataset) -> list[int]:
    return [LABEL_TO_INDEX[r["label"]] for r in _records_of(dataset)]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _branch_baseline(
    *,
    branch: str,
    model: nn.Module,
    train_dataset,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    """Baseline bắt buộc trước khi train: (a) đa số lớp của Train, (b) model epoch 0."""
    train_labels = _train_label_indices(train_dataset)
    # val_loader có thể bọc Subset khi smoke run; _records_of tôn trọng Subset
    val_labels = [LABEL_TO_INDEX[r["label"]] for r in _records_of(val_loader.dataset)]

    majority = majority_baseline_metrics(train_labels, val_labels)
    majority = {k: v for k, v in majority.items()}

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    epoch0 = evaluate_loader(model, val_loader, criterion, device)
    epoch0_public = {
        "val_loss": round(float(epoch0["loss"]), 6),
        "val_accuracy": round(float(epoch0["accuracy"]), 6),
        "val_macro_f1": round(float(epoch0["macro_f1"]), 6),
        "note": "Model chưa train (epoch 0) đánh giá trên Validation bằng đúng loader sẽ dùng khi train.",
    }
    payload = {
        "branch": branch,
        "majority_class_baseline_on_validation": majority,
        "untrained_model_epoch0_on_validation": epoch0_public,
        "reference": "Mọi kết quả train ở Bước 6/7 phải vượt baseline này mới có ý nghĩa.",
    }
    _write_json(out_dir / "baseline.json", payload)
    print(f"[baseline:{branch}] majority=class {majority.get('majority_class')} "
          f"acc={majority.get('accuracy', 0):.4f} macro_f1={majority.get('macro_f1', 0):.4f} | "
          f"epoch0 acc={epoch0_public['val_accuracy']:.4f} macro_f1={epoch0_public['val_macro_f1']:.4f}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bước 6 với cấu hình chống overfitting theo từng nhánh, kèm baseline.")
    parser.add_argument("--branch", choices=["face", "audio", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=None, help="Số epoch tối đa dùng chung khi không đặt Face/Audio riêng (mặc định: cả hai nhánh 60)")
    parser.add_argument("--face-epochs", type=int, default=None, help="Số epoch tối đa riêng cho Face")
    parser.add_argument("--audio-epochs", type=int, default=None, help="Số epoch tối đa riêng cho Audio")
    parser.add_argument("--baseline-only", action="store_true", help="Chỉ tính baseline, không train")
    parser.add_argument("--no-pretrained", action="store_true", help="Face ResNet18 train từ đầu (mặc định: pretrained ImageNet)")
    parser.add_argument("--face-lr", type=float, default=None)
    parser.add_argument("--face-backbone-lr", type=float, default=3e-5, help="Learning rate của backbone Face sau giai đoạn đóng băng")
    parser.add_argument("--face-freeze-epochs", type=int, default=2, help="Số epoch đầu chỉ train head Face (0 = không đóng băng)")
    parser.add_argument("--audio-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--audio-weight-decay", type=float, default=5e-4, help="Weight decay riêng cho nhánh tiếng (tập nhỏ, chống overfitting)")
    parser.add_argument("--face-batch-size", type=int, default=32)
    parser.add_argument("--audio-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--train-limit", type=int, default=0, help="Chỉ dùng cho smoke run (>0 = giới hạn mẫu train)")
    parser.add_argument("--val-limit", type=int, default=0, help="Chỉ dùng cho smoke run (>0 = giới hạn mẫu validation)")
    parser.add_argument("--no-augment", action="store_true", help="Tắt augmentation và SpecAugment cho split train (mặc định: bật, chỉ train)")
    parser.add_argument("--no-spec-augment", action="store_true", help="Chỉ tắt SpecAugment của Audio, giữ các augmentation sóng âm khác")
    parser.add_argument("--balanced-sampler", action="store_true", default=True, help="Bật sampler cân bằng lớp có giới hạn lặp (mặc định bật)")
    parser.add_argument("--no-balanced-sampler", dest="balanced_sampler", action="store_false", help="Tắt sampler cân bằng lớp")
    parser.add_argument("--max-repeat", type=int, default=4, help="Số lần lặp tối đa của mỗi mẫu gốc/khớp mỗi epoch khi dùng sampler cân bằng (mặc định 4)")
    parser.add_argument("--original-only", action="store_true", default=True, help="Chỉ dùng mẫu gốc khi train (mặc định bật); tắt bằng --no-original-only")
    parser.add_argument("--no-original-only", dest="original_only", action="store_false")
    parser.add_argument("--audio-normalization", choices=["dataset", "cmvn", "mean_only", "cmvn_mean"], default="cmvn", help="Chuẩn hóa log-mel audio: cmvn theo từng file (mặc định), dataset theo toàn tập, mean_only/cmvn_mean chỉ trừ trung bình theo từng file")
    parser.add_argument("--no-domain-augment", action="store_true", help="Tắt domain randomization cho audio train")
    parser.add_argument("--no-domain-randomization", dest="no_domain_augment", action="store_true", help="Alias của --no-domain-augment")
    parser.add_argument("--no-mixup", action="store_true", help="Tắt Mixup/CutMix của Face")
    parser.add_argument("--mixup-alpha", type=float, default=0.2, help="Tham số Beta cho Mixup của Face")
    parser.add_argument("--cutmix-alpha", type=float, default=1.0, help="Tham số Beta cho CutMix của Face")
    parser.add_argument("--mixup-prob", type=float, default=1.0, help="Xác suất áp dụng Mixup/CutMix cho mỗi batch Face")
    parser.add_argument("--ema-decay", type=float, default=0.995, help="Hệ số EMA trọng số; đặt 0.995 mặc định, dùng --no-ema để tắt")
    parser.add_argument("--no-ema", action="store_true", help="Tắt EMA trọng số")
    parser.add_argument("--min-delta", type=float, default=0.002, help="Mức cải thiện tối thiểu của điểm F1 đã làm mượt để tính là best mới")
    parser.add_argument("--smooth-window", type=int, default=3, help="Số epoch trong cửa sổ làm mượt điểm chọn checkpoint")
    parser.add_argument("--early-stopping-patience", type=int, default=None, help="Patience dùng chung khi không đặt Face/Audio riêng (mặc định: cả hai nhánh 15; 0 = tắt)")
    parser.add_argument("--face-patience", type=int, default=None, help="Patience riêng cho Face (0 = tắt)")
    parser.add_argument("--audio-patience", type=int, default=None, help="Patience riêng cho Audio (0 = tắt)")
    parser.add_argument("--log-file", type=Path, default=None, help="Ghi đồng thời toàn bộ log train ra file này (vẫn hiện trên console)")
    # --- Cấu hình khắc phục (docs/cach_khac_phuc.md) ---
    parser.add_argument("--face-grayscale", action="store_true", help="Face: chuyển ảnh về xám rồi lặp 3 kênh cho train/val/test (ablation lệch miền FER+ -> RAF-DB)")
    parser.add_argument("--face-augment-profile", choices=["strong", "moderate"], default="strong", help="Cường độ augmentation Face: moderate = crop 75-100%%, scale 0,90-1,10, erasing 0,15 (mặc định strong như cũ)")
    parser.add_argument("--domain-level", choices=["strong", "light"], default="strong", help="Audio domain randomization: light = SNR 20-35 dB, speed 0,90-1,10, không band-pass/reverb")
    parser.add_argument("--face-label-smoothing", type=float, default=0.05, help="Label smoothing riêng cho Face (khuyến nghị 0,10 theo docs/cach_khac_phuc.md mục 8)")
    parser.add_argument("--audio-label-smoothing", type=float, default=0.05, help="Label smoothing riêng cho Audio (mặc định 0,05)")
    parser.add_argument("--class-max-repeat", type=str, default="", help="Giới hạn lặp riêng theo lớp, ví dụ 'disgust=8,fear=6'; lớp không liệt kê dùng --max-repeat")
    parser.add_argument("--selection-min-recall-weight", type=float, default=0.3, help="Trọng số recall lớp yếu nhất trong điểm chọn checkpoint (0=tắt, chỉ macro-F1)")
    parser.add_argument("--tta-flip", action="store_true", help="Face: TTA lat ngang khi danh gia validation (trung binh logit goc + lat); chi ap cho nhanh mat")
    parser.add_argument("--loss-weight-power", type=float, default=0.0, help="Số mũ trọng số lớp cho CrossEntropyLoss: 0=tắt, 0.5=căn bậc hai tần suất ngược, 1.0=tỉ lệ nghịch đầy đủ (tính từ số mẫu gốc của Train)")
    args = parser.parse_args()

    # Kiểm tra miền giá trị sớm để không tốn một lần chạy Colab vì lỗi cấu hình.
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs phải >= 1")
    if args.face_epochs is not None and args.face_epochs < 1:
        parser.error("--face-epochs phải >= 1")
    if args.audio_epochs is not None and args.audio_epochs < 1:
        parser.error("--audio-epochs phải >= 1")
    if args.smooth_window < 1:
        parser.error("--smooth-window phải >= 1")
    if args.min_delta < 0:
        parser.error("--min-delta phải >= 0")
    if args.face_freeze_epochs < 0:
        parser.error("--face-freeze-epochs phải >= 0")
    if not args.no_ema and not (0.0 <= args.ema_decay < 1.0):
        parser.error("--ema-decay phải nằm trong [0, 1)")
    if not (0.0 <= args.mixup_prob <= 1.0):
        parser.error("--mixup-prob phải nằm trong [0, 1]")
    if args.mixup_alpha < 0 or args.cutmix_alpha < 0:
        parser.error("--mixup-alpha và --cutmix-alpha phải >= 0")
    if args.max_repeat < 1:
        parser.error("--max-repeat phải >= 1")
    if args.loss_weight_power < 0:
        parser.error("--loss-weight-power phải >= 0")
    if not (0.0 <= args.face_label_smoothing < 1.0):
        parser.error("--face-label-smoothing phải nằm trong [0, 1)")
    if not (0.0 <= args.audio_label_smoothing < 1.0):
        parser.error("--audio-label-smoothing phải nằm trong [0, 1)")
    class_max_repeat: dict[str, int] = {}
    if args.class_max_repeat.strip():
        for part in args.class_max_repeat.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                parser.error(f"--class-max-repeat sai định dạng: {part!r} (ví dụ disgust=8,fear=6)")
            name, _, value = part.partition("=")
            name = name.strip()
            if name not in EMOTIONS:
                parser.error(f"--class-max-repeat: lớp không hợp lệ {name!r}; hợp lệ: {EMOTIONS}")
            try:
                repeat_value = int(value.strip())
            except ValueError:
                parser.error(f"--class-max-repeat: giá trị lặp không phải số nguyên: {part!r}")
            if repeat_value < 1:
                parser.error("--class-max-repeat phải >= 1 cho mọi lớp")
            class_max_repeat[name] = repeat_value

    log_handle = None
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = args.log_file.open("a", encoding="utf-8", buffering=1)
        import sys as _sys

        class _Tee:
            def __init__(self, *streams):
                self.streams = streams

            def write(self, data):
                for s in self.streams:
                    s.write(data)
                    s.flush()

            def flush(self):
                for s in self.streams:
                    s.flush()

            def isatty(self):
                return False

        _sys.stdout = _Tee(_sys.stdout, log_handle)
        _sys.stderr = _Tee(_sys.stderr, log_handle)
        print(f"[log] Đang ghi log train đồng thời vào {args.log_file}", flush=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Đã chọn --device cuda nhưng máy không có GPU/CUDA khả dụng.")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")
    if device.type == "cpu":
        # Ép tối đa cpu_count-1 luồng (11) gây tranh chấp OpenMP/oversubscription
        # trên máy này và làm ResNet18 treo/không tiến triển; chẩn đoán thực tế
        # cho thấy 4 luồng chạy ổn định. Tôn trọng giới hạn người dùng đặt qua
        # biến môi trường TORCH_THREADS nếu có.
        env_threads = os.environ.get("TORCH_THREADS", "").strip()
        if env_threads.isdigit() and int(env_threads) > 0:
            threads = int(env_threads)
        else:
            threads = max(1, min(4, (os.cpu_count() or 4)))
        torch.set_num_threads(threads)
        try:
            if torch.get_num_interop_threads() > threads:
                torch.set_num_interop_threads(threads)
        except RuntimeError:
            pass  # interop threads chỉ đặt được trước khi có phép toán song song
        print(f"[device] CPU, torch threads={threads}. LƯU Ý: 60 epoch ResNet18 trên 35.000 ảnh bằng CPU sẽ rất lâu; nên chạy trên GPU/Colab.", flush=True)
    else:
        print(f"[device] {device} ({torch.cuda.get_device_name(0)})", flush=True)

    torch.manual_seed(args.seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = args.out_dir or (ROOT / "results" / "training" / f"step6_{timestamp}")
    branches = ["face", "audio"] if args.branch == "both" else [args.branch]
    summaries: dict[str, Any] = {}

    def _branch_epochs(branch_name: str) -> int:
        specific = args.face_epochs if branch_name == "face" else args.audio_epochs
        if specific is not None:
            return int(specific)
        if args.epochs is not None:
            return int(args.epochs)
        return 60

    def _branch_patience(branch_name: str) -> int | None:
        specific = args.face_patience if branch_name == "face" else args.audio_patience
        if specific is None:
            specific = args.early_stopping_patience
        if specific is None:
            specific = 15
        return int(specific) or None

    ema_decay = None if args.no_ema else float(args.ema_decay)

    for branch in branches:
        branch_dir = out_root / branch
        branch_dir.mkdir(parents=True, exist_ok=True)
        branch_epochs = _branch_epochs(branch)
        pretrained = False
        if branch == "face":
            pretrained = not args.no_pretrained
            normalization = "imagenet" if pretrained else "dataset"
            face_lr = args.face_lr if args.face_lr is not None else (3e-4 if pretrained else 1e-3)
            train_loader = face_loader(
                "face_train", "train", args.face_batch_size, args.num_workers, normalization,
                augment=not args.no_augment,
                original_only=args.original_only,
                balanced_sampler=args.balanced_sampler,
                max_repeat=args.max_repeat,
                grayscale=args.face_grayscale,
                augment_profile=args.face_augment_profile,
                class_max_repeat=class_max_repeat or None,
                seed=args.seed,
            )
            val_loader = face_loader("face_train", "validation", args.face_batch_size, args.num_workers, normalization, original_only=True, grayscale=args.face_grayscale, seed=args.seed)
            train_loader = _maybe_limit(train_loader, args.train_limit, args.seed)
            val_loader = _maybe_limit(val_loader, args.val_limit, args.seed)
            model = build_face_model(pretrained=pretrained)
            lr = face_lr
            extra = {
                "pretrained": pretrained,
                "face_normalization": normalization,
                "backbone_learning_rate": float(args.face_backbone_lr) if pretrained else None,
                "freeze_epochs": int(args.face_freeze_epochs) if pretrained else 0,
                "mixup_alpha": 0.0 if args.no_mixup else float(args.mixup_alpha),
                "cutmix_alpha": 0.0 if args.no_mixup else float(args.cutmix_alpha),
                "mixup_prob": float(args.mixup_prob),
                "balanced_sampler": bool(args.balanced_sampler),
                "max_repeat": int(args.max_repeat),
                "class_max_repeat": class_max_repeat,
                "grayscale": bool(args.face_grayscale),
                "face_tta_flip": bool(args.tta_flip),
                "face_augment_profile": args.face_augment_profile,
                "label_smoothing": float(args.face_label_smoothing),
                "original_only": bool(args.original_only),
                "train_sampler_num_samples": sampler_len(train_loader),
                "train_sampler_class_targets": getattr(train_loader.sampler, "class_targets", None),
            }
        else:
            use_spec_augment = not args.no_augment and not args.no_spec_augment
            domain_augment = not args.no_augment and not args.no_domain_augment
            train_loader = audio_loader(
                "audio_train", "train", args.audio_batch_size, args.num_workers,
                augment=not args.no_augment,
                spec_augment=use_spec_augment,
                normalization=args.audio_normalization,
                domain_augment=domain_augment,
                original_only=args.original_only,
                balanced_sampler=args.balanced_sampler,
                max_repeat=args.max_repeat,
                domain_level=args.domain_level,
                class_max_repeat=class_max_repeat or None,
                seed=args.seed,
            )
            val_loader = audio_loader("audio_train", "validation", args.audio_batch_size, args.num_workers, normalization=args.audio_normalization, domain_augment=False, original_only=True, seed=args.seed)
            train_loader = _maybe_limit(train_loader, args.train_limit, args.seed)
            val_loader = _maybe_limit(val_loader, args.val_limit, args.seed)
            model = build_audio_model()
            lr = args.audio_lr
            extra = {
                "pretrained": False,
                "audio_weight_decay": args.audio_weight_decay,
                "spec_augment_train": use_spec_augment,
                "audio_normalization": args.audio_normalization,
                "domain_augment_train": bool(domain_augment),
                "balanced_sampler": bool(args.balanced_sampler),
                "max_repeat": int(args.max_repeat),
                "class_max_repeat": class_max_repeat,
                "domain_level": args.domain_level if domain_augment else "off",
                "label_smoothing": float(args.audio_label_smoothing),
                "original_only": bool(args.original_only),
                "train_sampler_num_samples": sampler_len(train_loader),
                "train_sampler_class_targets": getattr(train_loader.sampler, "class_targets", None),
                "audio_architecture": {
                    "channels": list(model.channels),
                    "pooled_size": list(model.pooled_size),
                    "hidden_dim": int(model.hidden_dim),
                    "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                },
            }

        # ---- Baseline trước khi train (bắt buộc) ----
        # Truyền nguyên dataset của loader (kể cả khi bị bọc Subset lúc smoke)
        # để baseline đa số lớp tính đúng trên mẫu smoke, không dùng toàn bộ Train.
        _branch_baseline(
            branch=branch,
            model=model,
            train_dataset=train_loader.dataset,
            val_loader=val_loader,
            device=device,
            out_dir=branch_dir,
        )
        if args.baseline_only:
            summaries[branch] = {"baseline_only": True, **extra}
            continue

        _class_weights = None
        if args.loss_weight_power > 0:
            # Tính theo tổng hiệu dụng SAU sampler cân bằng (nếu có) để không đếm trùng:
            # trọng số tổng theo lớp = sampler_target * CE_weight. Dùng số mẫu gốc sẽ
            # nhân đôi mức ưu tiên cho disgust/neutral vốn đã được sampler kéo lên.
            _targets = getattr(train_loader.sampler, "class_targets", None)
            if _targets:
                _counts = [_targets.get(label, 0) for label in EMOTIONS]
                _src = "sampler_target"
            else:
                _counts = [0] * len(EMOTIONS)
                for _r in _records_of(train_loader.dataset):
                    _counts[LABEL_TO_INDEX[_r["label"]]] += 1
                _src = "original_count"
            _total = sum(_counts)
            _class_weights = [((_total / (len(EMOTIONS) * max(c, 1))) ** args.loss_weight_power) for c in _counts]
            print(f"[loss-weight:{branch}] source={_src} counts={_counts} weights={[round(w, 3) for w in _class_weights]}", flush=True)
        branch_weight_decay = args.audio_weight_decay if branch == "audio" else args.weight_decay
        is_face = branch == "face"
        summary = train_branch(
            branch_name=branch,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=branch_epochs,
            scheduler_epochs=branch_epochs,
            learning_rate=lr,
            weight_decay=branch_weight_decay,
            device=device,
            out_dir=branch_dir,
            seed=args.seed,
            early_stopping_patience=_branch_patience(branch),
            min_delta=float(args.min_delta),
            smooth_window=int(args.smooth_window),
            ema_decay=ema_decay,
            backbone_lr=float(args.face_backbone_lr) if is_face and pretrained else None,
            freeze_epochs=int(args.face_freeze_epochs) if is_face and pretrained else 0,
            mixup_alpha=float(args.mixup_alpha) if is_face and not args.no_mixup else 0.0,
            cutmix_alpha=float(args.cutmix_alpha) if is_face and not args.no_mixup else 0.0,
            mixup_prob=float(args.mixup_prob),
            label_smoothing=float(args.face_label_smoothing) if is_face else float(args.audio_label_smoothing),
            class_weights=_class_weights,
            selection_min_recall_weight=float(args.selection_min_recall_weight),
            tta_flip=bool(args.tta_flip) if is_face else False,
        )
        extra = {
            **extra,
            "weight_decay": branch_weight_decay,
            "augment_train": not args.no_augment,
            "ema_decay": ema_decay,
            "min_delta": float(args.min_delta),
            "smooth_window": int(args.smooth_window),
            "early_stopping_patience": _branch_patience(branch),
        }
        # Lưu vào cả train_summary.json theo nhánh để evaluate_test đọc được
        # đúng chế độ chuẩn hóa của nhánh Face.
        _write_json(branch_dir / "train_summary.json", {**summary, **extra})
        summaries[branch] = {**summary, **extra}

    combined = {
        "step": "Bước 6 - huấn luyện từng nhánh",
        "branches": branches,
        "epochs_per_branch_requested": {
            branch: summaries.get(branch, {}).get("epochs_requested", _branch_epochs(branch))
            for branch in branches
        },
        "baseline_only": bool(args.baseline_only),
        "device": str(device),
        "label_order": EMOTIONS,
        "summaries": summaries,
    }
    _write_json(out_root / "train_summary.json", combined)
    print(f"[done] Kết quả tại {out_root}", flush=True)


if __name__ == "__main__":
    main()
