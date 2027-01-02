"""Vòng lặp huấn luyện một nhánh (Bước 6): đánh giá theo epoch, ghi log CSV,
lưu checkpoint tốt nhất trên Validation, vẽ biểu đồ theo dõi.

Cải tiến chọn checkpoint (so với bản cũ chỉ lấy đỉnh F1 thô):
- Điểm chọn là macro-F1 Validation đã làm mượt bằng trung bình trượt
  ``smooth_window`` epoch, và chỉ tính là cải thiện khi vượt best cũ ít nhất
  ``min_delta``. Cách này tránh chọn nhầm một đỉnh nhiễu ngẫu nhiên, đặc biệt
  trên tập validation nhỏ của nhánh tiếng.
- Tuỳ chọn EMA trọng số: đánh giá cả trọng số thô và trọng số EMA sau mỗi
  epoch, checkpoint tốt nhất sẽ thuộc về bản nào có điểm làm mượt cao hơn.
- ``scheduler_epochs`` tách riêng khỏi tổng số epoch tối đa để lịch cosine
  đi hết chu trình ngay cả khi dừng sớm.
- Tuỳ chọn Mixup/CutMix theo batch (mặc định tắt; CLI bật cho nhánh mặt).

Không dùng Test trong lúc train/lựa chọn checkpoint. Test chỉ đánh giá ở Bước 7
sau khi đã chốt checkpoint tốt nhất của từng nhánh.
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import compute_metrics
from .plots import plot_training_history

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_accuracy", "train_macro_f1",
    "val_loss", "val_accuracy", "val_macro_f1", "val_macro_f1_smooth", "val_min_class_recall", "val_min_class_recall_ema",
    "val_macro_f1_ema", "val_loss_ema", "selection_score", "is_best_checkpoint",
    "seconds",
]


class _Ema:
    """Exponential Moving Average của toàn bộ state_dict (tham số + buffer)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"EMA decay phải nằm trong [0, 1), nhận {decay}.")
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        alpha = 1.0 - self.decay
        # Chỉ EMA các tham số học được (float). Buffer của BatchNorm
        # (running_mean/running_var/num_batches_tracked) phải lấy bản mới nhất
        # của model; nếu EMA luôn buffer thì thống kê BN bị trễ hàng nghìn bước
        # và trọng số EMA gần như không dùng được (nhánh audio ít batch/epoch).
        param_keys = {name for name, _ in model.named_parameters()}
        for key, value in model.state_dict().items():
            target = self.shadow[key]
            if key in param_keys and value.dtype.is_floating_point:
                target.mul_(self.decay).add_(value.detach(), alpha=alpha)
            else:
                target.copy_(value)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.shadow.items()}

    def load_into(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow)


def _mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    mixup_alpha: float,
    cutmix_alpha: float,
    mixup_prob: float,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Trộn batch bằng Mixup hoặc CutMix; trả về (x, y_gốc, y_bị_tráo, lambda)."""
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return x, y, y, 1.0
    if rng.random() > mixup_prob:
        return x, y, y, 1.0
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or rng.random() < 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    lam = rng.betavariate(alpha, alpha)
    lam = min(max(lam, 0.0), 1.0)
    perm = torch.randperm(x.size(0), device=x.device)
    y_perm = y[perm]
    if use_cutmix and x.dim() == 4:
        _, _, height, width = x.shape
        cut_ratio = (1.0 - lam) ** 0.5
        cut_w = int(width * cut_ratio)
        cut_h = int(height * cut_ratio)
        cx = rng.randint(0, width) if width > 0 else 0
        cy = rng.randint(0, height) if height > 0 else 0
        x1 = max(cx - cut_w // 2, 0)
        x2 = min(cx + cut_w // 2, width)
        y1 = max(cy - cut_h // 2, 0)
        y2 = min(cy + cut_h // 2, height)
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / float(height * width)
        return x, y, y_perm, float(lam)
    x = lam * x + (1.0 - lam) * x[perm]
    return x, y, y_perm, float(lam)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
    ema: _Ema | None = None,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mixup_prob: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[float, float, float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
    # Backbone đang đóng băng (fine-tune phân tầng) phải ở chế độ eval để
    # BatchNorm không cập nhật thống kê chạy trong giai đoạn chỉ train head.
    if training and getattr(model, "backbone_frozen", False) and hasattr(model, "backbone_modules"):
        for module in model.backbone_modules:  # type: ignore[attr-defined]
            module.eval()
    if rng is None:
        rng = random.Random(1234)
    total_loss = 0.0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    amp_enabled = scaler is not None and scaler.is_enabled()
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
            x_batch, y_a, y_b, lam = _mixup_cutmix(
                x_batch, y_batch,
                mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha,
                mixup_prob=mixup_prob, rng=rng,
            )
        else:
            y_a = y_b = y_batch
            lam = 1.0
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(x_batch)
            if lam < 1.0:
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, y_a)
        if training:
            if scaler is not None and amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if ema is not None:
                ema.update(model)
        preds = logits.argmax(dim=1).detach().cpu().tolist()
        y_true.extend(y_batch.detach().cpu().tolist())
        y_pred.extend(preds)
        batch_n = len(y_batch)
        total_loss += float(loss.detach().cpu()) * batch_n
        total_count += batch_n
    metrics = compute_metrics(y_true, y_pred)
    return (total_loss / max(total_count, 1), metrics["accuracy"], metrics["macro_f1"], y_true, y_pred)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tta_flip: bool = False,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x_batch)
                if tta_flip and x_batch.ndim == 4:
                    logits = 0.5 * (logits + model(torch.flip(x_batch, dims=[3])))
                loss = criterion(logits, y_batch)
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(y_batch.cpu().tolist())
            loss_sum += float(loss.cpu()) * len(y_batch)
            count += len(y_batch)
    metrics = compute_metrics(y_true, y_pred)
    return {"loss": loss_sum / max(count, 1), **metrics, "y_true": y_true, "y_pred": y_pred}


def _evaluate_with_state(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    tta_flip: bool = False,
) -> dict[str, Any]:
    """Đánh giá bằng một state_dict cho trước rồi khôi phục trọng số hiện tại."""
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    try:
        model.load_state_dict(state)
        return evaluate_loader(model, val_loader, criterion, device, tta_flip=tta_flip)
    finally:
        model.load_state_dict(backup)


def _smooth(values: list[float], window: int) -> float:
    recent = values[-max(window, 1):]
    return sum(recent) / len(recent) if recent else 0.0


def _param_list(params: Iterable[torch.nn.Parameter] | None) -> list[torch.nn.Parameter]:
    return list(params) if params is not None else []


def train_branch(
    *,
    branch_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    device: torch.device | None = None,
    out_dir: Path,
    seed: int = 42,
    early_stopping_patience: int | None = None,
    scheduler_epochs: int | None = None,
    min_delta: float = 0.002,
    smooth_window: int = 3,
    ema_decay: float | None = None,
    backbone_lr: float | None = None,
    freeze_epochs: int = 0,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    mixup_prob: float = 1.0,
    label_smoothing: float = 0.05,
    class_weights: list[float] | None = None,
    selection_min_recall_weight: float = 0.3,
    tta_flip: bool = False,
) -> dict[str, Any]:
    """Train 1 nhánh; checkpoint chọn theo macro-F1 Validation đã làm mượt.

    ``backbone_lr``/``freeze_epochs`` chỉ có tác dụng khi model có
    ``backbone_parameters()``, ``head_parameters()`` và ``set_backbone_frozen()``
    (hiện là FaceResNet18). ``ema_decay=None`` tắt EMA.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    has_staged_hooks = (
        hasattr(model, "backbone_parameters")
        and hasattr(model, "head_parameters")
        and hasattr(model, "set_backbone_frozen")
    )
    # LR phân tầng (backbone/head riêng) hoạt động độc lập với việc đóng băng:
    # kể cả khi freeze_epochs=0, backbone vẫn dùng backbone_lr thấp hơn.
    differential_lr = backbone_lr is not None and has_staged_hooks
    staged = differential_lr and freeze_epochs > 0
    if staged:
        model.set_backbone_frozen(True)  # type: ignore[attr-defined]

    _cw = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights else None
    criterion = nn.CrossEntropyLoss(weight=_cw, label_smoothing=float(label_smoothing))
    backbone_params = _param_list(model.backbone_parameters()) if differential_lr else []
    head_params = _param_list(model.head_parameters()) if differential_lr else []
    if backbone_params and head_params:
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": float(backbone_lr)},
                {"params": head_params, "lr": float(learning_rate)},
            ],
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    t_max = max(int(scheduler_epochs or epochs), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = _Ema(model, ema_decay) if ema_decay is not None else None

    history_csv = out_dir / "history.csv"
    history_plot = out_dir / "training_curves.png"
    best_path = out_dir / "best.pt"
    best_ema_path = out_dir / "best_ema.pt"
    last_path = out_dir / "last.pt"

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{branch_name}] device={device} epochs={epochs} scheduler_Tmax={t_max} "
        f"lr={learning_rate} backbone_lr={backbone_lr if differential_lr else '-'} freeze_epochs={freeze_epochs if staged else 0} "
        f"ema_decay={ema_decay} min_delta={min_delta} smooth_window={smooth_window} "
        f"mixup={mixup_alpha} cutmix={cutmix_alpha} trainable={trainable:,}",
        flush=True,
    )

    best_score = float("-inf")
    best_epoch = 0
    best_kind = "raw"
    best_raw_f1 = 0.0
    best_smooth = 0.0
    best_val_accuracy = 0.0
    best_ema_score = float("-inf")
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    raw_f1_history: list[float] = []
    ema_f1_history: list[float] = []
    raw_minrec_history: list[float] = []
    ema_minrec_history: list[float] = []
    best_min_class_recall = 0.0

    with history_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            started = time.time()
            if staged and hasattr(model, "set_backbone_frozen"):
                frozen_now = epoch <= freeze_epochs
                model.set_backbone_frozen(frozen_now)  # type: ignore[attr-defined]
                if epoch == freeze_epochs + 1:
                    print(f"[{branch_name}] Mở băng backbone tại epoch {epoch} (backbone_lr={backbone_lr}).", flush=True)
            lr_now = float(optimizer.param_groups[-1]["lr"])
            train_loss, train_acc, train_f1, _, _ = _run_epoch(
                model, train_loader, criterion, device, optimizer, scaler,
                ema=ema, mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha,
                mixup_prob=mixup_prob, rng=rng,
            )
            scheduler.step()
            val = evaluate_loader(model, val_loader, criterion, device, tta_flip=tta_flip)
            raw_f1 = float(val["macro_f1"])
            raw_min_rec = float(val.get("min_class_recall", 0.0))
            raw_f1_history.append(raw_f1)
            raw_minrec_history.append(raw_min_rec)
            smooth_raw = _smooth(raw_f1_history, smooth_window)
            smooth_raw_minrec = _smooth(raw_minrec_history, smooth_window)

            ema_val_loss = ""
            ema_f1 = ""
            ema_min_rec = ""
            smooth_ema = float("-inf")
            smooth_ema_minrec = float("-inf")
            if ema is not None:
                ema_metrics = _evaluate_with_state(model, ema.shadow, val_loader, criterion, device, tta_flip=tta_flip)
                ema_f1 = float(ema_metrics["macro_f1"])
                ema_min_rec = float(ema_metrics.get("min_class_recall", 0.0))
                ema_val_loss = float(ema_metrics["loss"])
                ema_f1_history.append(ema_f1)
                ema_minrec_history.append(float(ema_min_rec))
                smooth_ema = _smooth(ema_f1_history, smooth_window)
                smooth_ema_minrec = _smooth(ema_minrec_history, smooth_window)

            # Điểm chọn checkpoint gồm cả recall lớp yếu nhất để lớp hiếm
            # (disgust/fear) không bị hy sinh vì macro-F1 trung bình.
            raw_score = smooth_raw + float(selection_min_recall_weight) * smooth_raw_minrec
            ema_score = (smooth_ema + float(selection_min_recall_weight) * smooth_ema_minrec) if ema is not None else float("-inf")
            use_ema = ema is not None and ema_score >= raw_score
            selection_score = ema_score if use_ema else raw_score
            chosen_kind = "ema" if use_ema else "raw"
            chosen_f1 = ema_f1 if use_ema else raw_f1
            chosen_acc = float(val["accuracy"]) if not use_ema else float(ema_metrics["accuracy"])  # type: ignore[possibly-undefined]
            chosen_smooth = smooth_ema if use_ema else smooth_raw
            chosen_min_rec = float(ema_min_rec) if (use_ema and ema_min_rec != "") else raw_min_rec

            is_best = best_epoch == 0 or selection_score > best_score + min_delta
            seconds = time.time() - started
            row = {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "train_macro_f1": round(train_f1, 6),
                "val_loss": round(float(val["loss"]), 6),
                "val_accuracy": round(float(val["accuracy"]), 6),
                "val_macro_f1": round(raw_f1, 6),
                "val_macro_f1_smooth": round(smooth_raw, 6),
                "val_min_class_recall": round(raw_min_rec, 6),
                "val_min_class_recall_ema": round(float(ema_min_rec), 6) if ema_min_rec != "" else "", 
                "val_macro_f1_ema": round(float(ema_f1), 6) if ema_f1 != "" else "",
                "val_loss_ema": round(float(ema_val_loss), 6) if ema_val_loss != "" else "",
                "selection_score": round(float(selection_score), 6),
                "is_best_checkpoint": int(is_best),
                "seconds": round(seconds, 2),
            }
            history.append(row)
            writer.writerow(row)
            f.flush()
            plot_training_history(history_csv, history_plot)
            ema_text = f" ema_F1={float(ema_f1):.4f}" if ema_f1 != "" else ""
            print(
                f"[{branch_name}] epoch {epoch}/{epochs} "
                f"train_loss={train_loss:.4f} train_F1={train_f1:.4f} | "
                f"val_loss={float(val['loss']):.4f} val_acc={float(val['accuracy']):.4f} "
                f"val_F1={raw_f1:.4f} smooth_F1={smooth_raw:.4f}{ema_text} sel={selection_score:.4f}({chosen_kind}) | {seconds:.1f}s",
                flush=True,
            )
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_macro_f1": raw_f1, "val_accuracy": float(val["accuracy"]), "selection_score": float(selection_score), "checkpoint_kind": "raw"},
                last_path,
            )
            if ema is not None and (best_ema_score == float("-inf") or smooth_ema > best_ema_score + min_delta):
                best_ema_score = smooth_ema
                torch.save(
                    {"epoch": epoch, "model_state_dict": ema.state_dict(), "val_macro_f1": float(ema_f1), "val_macro_f1_smooth": float(smooth_ema), "val_accuracy": float(ema_metrics["accuracy"]), "selection_score": float(smooth_ema), "checkpoint_kind": "ema"},  # type: ignore[possibly-undefined]
                    best_ema_path,
                )
            if is_best:
                best_score = float(selection_score)
                best_epoch = epoch
                best_kind = chosen_kind
                best_raw_f1 = float(chosen_f1)
                best_smooth = float(chosen_smooth)
                best_val_accuracy = float(chosen_acc)
                best_min_class_recall = float(chosen_min_rec)
                epochs_without_improvement = 0
                chosen_state = ema.state_dict() if use_ema else model.state_dict()
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": chosen_state,
                        "val_macro_f1": float(chosen_f1),
                        "val_macro_f1_smooth": float(chosen_smooth),
                        "val_accuracy": float(chosen_acc),
                        "selection_score": float(selection_score),
                        "checkpoint_kind": chosen_kind,
                    },
                    best_path,
                )
            else:
                epochs_without_improvement += 1
                if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
                    print(f"[{branch_name}] Dừng sớm sau epoch {epoch} (không cải thiện quá min_delta={min_delta} trong {early_stopping_patience} epoch).", flush=True)
                    break

    summary = {
        "branch": branch_name,
        "epochs_requested": epochs,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_checkpoint_kind": best_kind,
        "best_val_macro_f1": best_raw_f1,
        "best_val_macro_f1_smooth": best_smooth,
        "best_selection_score": best_score if best_epoch else None,
        "best_val_accuracy": best_val_accuracy,
        "best_val_min_class_recall": best_min_class_recall,
        "selection_min_recall_weight": float(selection_min_recall_weight),
        "tta_flip": bool(tta_flip),
        "device": str(device),
        "learning_rate": learning_rate,
        "backbone_learning_rate": float(backbone_lr) if differential_lr and backbone_lr is not None else None,
        "freeze_epochs": int(freeze_epochs) if staged else 0,
        "weight_decay": weight_decay,
        "criterion": f"CrossEntropyLoss(label_smoothing={float(label_smoothing)})",
        "label_smoothing": float(label_smoothing),
        "class_weights": list(class_weights) if class_weights else None,
        "optimizer": "AdamW",
        "scheduler": f"CosineAnnealingLR(T_max={t_max})",
        "checkpoint_selection": (
            f"Điểm tổng hợp = macro-F1 Validation làm mượt + {float(selection_min_recall_weight)}*recall lớp yếu nhất làm mượt (cửa sổ {smooth_window}) tốt nhất, "
            f"cải thiện tối thiểu min_delta={min_delta}, xét cả trọng số thô và EMA (không dùng Test)"
        ),
        "ema_decay": ema_decay,
        "min_delta": min_delta,
        "smooth_window": smooth_window,
        "mixup_alpha": mixup_alpha,
        "cutmix_alpha": cutmix_alpha,
        "mixup_prob": mixup_prob,
        "history_csv": history_csv.as_posix(),
        "history_plot": history_plot.as_posix(),
        "best_checkpoint": best_path.as_posix(),
        "best_ema_checkpoint": best_ema_path.as_posix() if ema is not None else None,
        "last_checkpoint": last_path.as_posix(),
        "final_epoch": history[-1] if history else None,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{branch_name}] xong. Best epoch={best_epoch} kind={best_kind} val_macro_f1={best_raw_f1:.4f} smooth={best_smooth:.4f} -> {out_dir}", flush=True)
    return summary
