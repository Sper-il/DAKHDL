"""Vòng lặp huấn luyện một nhánh (Bước 6): đánh giá theo epoch, ghi log CSV,
lưu checkpoint tốt nhất theo macro-F1 trên Validation, vẽ biểu đồ theo dõi.

Không dùng Test trong lúc train/lựa chọn checkpoint. Test chỉ đánh giá ở Bước 7
sau khi đã chốt checkpoint tốt nhất của từng nhánh.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import compute_metrics
from .plots import plot_training_history

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "train_accuracy", "train_macro_f1",
    "val_loss", "val_accuracy", "val_macro_f1", "seconds",
]


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any | None = None,
) -> tuple[float, float, float, list[int], list[int]]:
    training = optimizer is not None
    model.train(training)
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
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
        if training:
            if scaler is not None and amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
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
                loss = criterion(logits, y_batch)
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            y_true.extend(y_batch.cpu().tolist())
            loss_sum += float(loss.cpu()) * len(y_batch)
            count += len(y_batch)
    metrics = compute_metrics(y_true, y_pred)
    return {"loss": loss_sum / max(count, 1), **metrics, "y_true": y_true, "y_pred": y_pred}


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
) -> dict[str, Any]:
    """Train 1 nhánh trong ``epochs`` epoch; ghi history.csv, checkpoint, biểu đồ.

    Checkpoint được chọn theo macro-F1 Validation cao nhất (không nhìn Test).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history_csv = out_dir / "history.csv"
    history_plot = out_dir / "training_curves.png"
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{branch_name}] device={device} epochs={epochs} lr={learning_rate} trainable={trainable:,}", flush=True)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    with history_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            started = time.time()
            lr_now = float(optimizer.param_groups[0]["lr"])
            train_loss, train_acc, train_f1, _, _ = _run_epoch(
                model, train_loader, criterion, device, optimizer, scaler
            )
            scheduler.step()
            val = evaluate_loader(model, val_loader, criterion, device)
            seconds = time.time() - started
            row = {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "train_macro_f1": round(train_f1, 6),
                "val_loss": round(float(val["loss"]), 6),
                "val_accuracy": round(float(val["accuracy"]), 6),
                "val_macro_f1": round(float(val["macro_f1"]), 6),
                "seconds": round(seconds, 2),
            }
            history.append(row)
            writer.writerow(row)
            f.flush()
            plot_training_history(history_csv, history_plot)
            print(
                f"[{branch_name}] epoch {epoch}/{epochs} "
                f"train_loss={train_loss:.4f} train_F1={train_f1:.4f} | "
                f"val_loss={float(val['loss']):.4f} val_acc={float(val['accuracy']):.4f} "
                f"val_F1={float(val['macro_f1']):.4f} | {seconds:.1f}s",
                flush=True,
            )
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_macro_f1": float(val["macro_f1"]), "val_accuracy": float(val["accuracy"])},
                last_path,
            )
            if float(val["macro_f1"]) > best_val_f1:
                best_val_f1 = float(val["macro_f1"])
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict(), "val_macro_f1": best_val_f1, "val_accuracy": float(val["accuracy"])},
                    best_path,
                )
            else:
                epochs_without_improvement += 1
                if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
                    print(f"[{branch_name}] Dừng sớm sau epoch {epoch} (không cải thiện {early_stopping_patience} epoch).", flush=True)
                    break

    summary = {
        "branch": branch_name,
        "epochs_requested": epochs,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "device": str(device),
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "criterion": "CrossEntropyLoss(label_smoothing=0.05)",
        "optimizer": "AdamW",
        "scheduler": f"CosineAnnealingLR(T_max={epochs})",
        "checkpoint_selection": "macro-F1 cao nhất trên Validation (không dùng Test)",
        "history_csv": history_csv.as_posix(),
        "history_plot": history_plot.as_posix(),
        "best_checkpoint": best_path.as_posix(),
        "last_checkpoint": last_path.as_posix(),
        "final_epoch": history[-1] if history else None,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{branch_name}] xong. Best epoch={best_epoch} val_macro_f1={best_val_f1:.4f} -> {out_dir}", flush=True)
    return summary
