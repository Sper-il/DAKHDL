"""CLI huấn luyện Bước 6: baseline + train cho từng nhánh.

Mặc định Colab T4: 60 epoch/nhánh, dừng sớm sau 15 epoch không cải thiện,
augmentation chỉ áp dụng cho split train. Chạy đầy đủ (máy có GPU / Colab):
    python -m src.training.train_cli --branch both --epochs 60 --early-stopping-patience 15

Chỉ làm baseline (đa số lớp + model chưa train ở epoch 0), không train:
    python -m src.training.train_cli --branch both --baseline-only

Kiểm tra nhanh bằng smoke run (chỉ vài batch/epoch, KHÔNG phải 100 epoch đầy đủ;
limit nên là bội số của 7 để mẫu phân tầng cân bằng đều các lớp):
    python -m src.training.train_cli --branch audio --epochs 1 \
        --train-limit 70 --val-limit 70 --out-dir results/training/smoke_step6

Mặc định mỗi nhánh train đúng số epoch truyền vào (mặc định 100), ghi
history.csv + biểu đồ training_curves.png + checkpoint best.pt/last.pt
vào <out-dir>/<branch>/. Checkpoint chọn theo macro-F1 Validation, không dùng Test.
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
    shuffle = isinstance(loader.sampler, torch.utils.data.RandomSampler)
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
    parser = argparse.ArgumentParser(description="Train Bước 6 (mặc định 60 epoch/nhánh) kèm baseline.")
    parser.add_argument("--branch", choices=["face", "audio", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=60, help="Số epoch TỐI ĐA cho MỖI nhánh (mặc định 60)")
    parser.add_argument("--baseline-only", action="store_true", help="Chỉ tính baseline, không train")
    parser.add_argument("--no-pretrained", action="store_true", help="Face ResNet18 train từ đầu (mặc định: pretrained ImageNet)")
    parser.add_argument("--face-lr", type=float, default=None)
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
    parser.add_argument("--no-augment", action="store_true", help="Tắt augmentation cho split train (mặc định: bật, chỉ train)")
    parser.add_argument("--early-stopping-patience", type=int, default=15, help="Dừng sớm sau N epoch val macro-F1 không cải thiện (mặc định 15; 0 = tắt)")
    parser.add_argument("--log-file", type=Path, default=None, help="Ghi đồng thời toàn bộ log train ra file này (vẫn hiện trên console)")
    args = parser.parse_args()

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
        print(f"[device] CPU, torch threads={threads}. LƯU Ý: 100 epoch ResNet18 trên 35.000 ảnh bằng CPU sẽ rất lâu; nên chạy trên GPU/Colab.", flush=True)
    else:
        print(f"[device] {device} ({torch.cuda.get_device_name(0)})", flush=True)

    torch.manual_seed(args.seed)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = args.out_dir or (ROOT / "results" / "training" / f"step6_{timestamp}")
    branches = ["face", "audio"] if args.branch == "both" else [args.branch]
    summaries: dict[str, Any] = {}

    for branch in branches:
        branch_dir = out_root / branch
        branch_dir.mkdir(parents=True, exist_ok=True)
        if branch == "face":
            pretrained = not args.no_pretrained
            normalization = "imagenet" if pretrained else "dataset"
            face_lr = args.face_lr if args.face_lr is not None else (3e-4 if pretrained else 1e-3)
            train_loader = face_loader(
                "face_train", "train", args.face_batch_size, args.num_workers, normalization,
                augment=not args.no_augment,
            )
            val_loader = face_loader("face_train", "validation", args.face_batch_size, args.num_workers, normalization)
            train_loader = _maybe_limit(train_loader, args.train_limit, args.seed)
            val_loader = _maybe_limit(val_loader, args.val_limit, args.seed)
            model = build_face_model(pretrained=pretrained)
            lr = face_lr
            extra = {"pretrained": pretrained, "face_normalization": normalization}
        else:
            train_loader = audio_loader(
                "audio_train", "train", args.audio_batch_size, args.num_workers,
                augment=not args.no_augment,
            )
            val_loader = audio_loader("audio_train", "validation", args.audio_batch_size, args.num_workers)
            train_loader = _maybe_limit(train_loader, args.train_limit, args.seed)
            val_loader = _maybe_limit(val_loader, args.val_limit, args.seed)
            model = build_audio_model()
            lr = args.audio_lr
            extra = {"pretrained": False, "audio_weight_decay": args.audio_weight_decay}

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

        branch_weight_decay = args.audio_weight_decay if branch == "audio" else args.weight_decay
        summary = train_branch(
            branch_name=branch,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            learning_rate=lr,
            weight_decay=branch_weight_decay,
            device=device,
            out_dir=branch_dir,
            seed=args.seed,
            early_stopping_patience=(args.early_stopping_patience or None),
        )
        extra = {**extra, "weight_decay": branch_weight_decay, "augment_train": not args.no_augment}
        summaries[branch] = {**summary, **extra}

    combined = {
        "step": "Bước 6 - huấn luyện từng nhánh",
        "branches": branches,
        "epochs_per_branch_requested": args.epochs,
        "baseline_only": bool(args.baseline_only),
        "device": str(device),
        "label_order": EMOTIONS,
        "summaries": summaries,
    }
    _write_json(out_root / "train_summary.json", combined)
    print(f"[done] Kết quả tại {out_root}", flush=True)


if __name__ == "__main__":
    main()
