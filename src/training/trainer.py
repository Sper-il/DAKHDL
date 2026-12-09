"""Vòng train chuẩn: config hóa, checkpoint best/last, early stopping, resume.

Đây là **Trainer duy nhất** của project — dùng chung cho:
  - `src/training/__main__.py`  (train 1 nhánh từ config)
  - `src/training/baseline.py` (chế độ `baseline` / `final`)
  - `src/training/tuner.py`    (random search siêu tham số — mỗi trial 1 Trainer)

Vì vậy API phải hỗ trợ đầy đủ các siêu tham số mà khối T cần:
`label_smoothing`, `class_weight_power`, `spec_augment_prob` (áp ở transform),
`mixed_precision`, `channels_last`, `seed`.

**Sau mỗi lần fit**, Trainer ghi ra:
  - `<run_dir>/metrics.json` — gồm `history` (mỗi epoch), `best` (epoch tốt nhất),
    `hyperparameters` — đây là schema mà `src/evaluation/tuning_report.py` và
    `src/evaluation/visualize_html.py` đọc.
  - `<run_dir>/epochs.csv` — để `src/evaluation/visualize.py::plot_loss_curve` vẽ.
  - `<ckpt_dir>/best.pt` — checkpoint tốt nhất (khoá `"model"` để
    `src/evaluation/__main__.py::load_model` nạp được).
"""
from __future__ import annotations

import csv
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.tensorboard import SummaryWriter

logger = logging.getLogger(__name__)

__all__ = ["Trainer"]


# ----------------------------------------------------------------- tiện ích
def _set_seed(seed: int):
    """Cố định hạt giống ngẫu nhiên (Python + NumPy + PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_scaler(enabled: bool):
    """Tạo GradScaler, tương thích cả API cũ (`torch.cuda.amp`) và mới (`torch.amp`)."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - PyTorch cũ
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    """Ngữ cảnh AMP, tương thích cả API cũ và mới."""
    if not enabled:
        return torch.autocast(device_type="cuda", enabled=False)
    try:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    except (AttributeError, TypeError):  # pragma: no cover - PyTorch cũ
        return torch.cuda.amp.autocast(enabled=True)


def _class_weights(class_counts, power: float) -> torch.Tensor | None:
    """Trọng số lớp = `(1/count)^power`, chuẩn hoá trung bình = 1.

    `power = 0` -> không dùng trọng số (trả None) — mặc định cho tập đã cân bằng.
    """
    if not class_counts or power <= 0:
        return None
    counts = [max(int(c), 1) for c in class_counts]
    w = [(1.0 / c) ** power for c in counts]
    trung_binh = sum(w) / len(w)
    if trung_binh <= 0:
        return None
    return torch.tensor([x / trung_binh for x in w], dtype=torch.float32)


def _batch_input(batch: dict) -> torch.Tensor:
    """Lấy tensor đầu vào từ batch (hỗ trợ `image` / `mel` / `waveform`)."""
    for k in ("image", "mel", "waveform"):
        if k in batch:
            return batch[k]
    raise KeyError(f"Batch không có khoá 'image'/'mel'/'waveform': {list(batch)}")


class Trainer:
    """Train 1 nhánh (face hoặc audio).

    Args:
        model: model đã dựng xong (không tự dựng).
        train_loader / val_loader: DataLoader trả về dict `{"<input>": tensor, "label": tensor}`.
        lr: learning rate (AdamW).
        weight_decay: hệ số weight decay cho AdamW.
        epochs: số epoch tối đa.
        patience: early stopping — dừng sau `patience` epoch liên tiếp không cải thiện.
        grad_clip: ngưỡng cắt gradient (0 = tắt).
        device: `"cuda"` / `"cpu"` — mặc định auto.
        ckpt_dir: nơi lưu `best.pt` / `last.pt`.
        run_dir: nơi lưu `metrics.json` / `epochs.csv` / TensorBoard.
        seed: hạt giống ngẫu nhiên.
        mixed_precision: bật AMP FP16 (chỉ có tác dụng trên CUDA).
        label_smoothing: làm mượt nhãn trong CrossEntropy (0 = tắt).
        class_weight_power: bật trọng số lớp `(1/count)^power` (0 = tắt).
        class_counts: số mẫu từng lớp trong tập train (cần khi `class_weight_power > 0`).
        channels_last: chuyển tensor 4D sang NHWC để tận dụng tensor core.
        hyperparameters: dict siêu tham số để ghi vào `metrics.json` (cho báo cáo).
    """

    def __init__(self, model: nn.Module, train_loader, val_loader,
                 lr: float = 3e-4, weight_decay: float = 1e-4,
                 epochs: int = 30, patience: int = 7,
                 grad_clip: float = 1.0, device: str | None = None,
                 ckpt_dir: str | Path = "models/checkpoints",
                 run_dir: str | Path | None = None,
                 seed: int = 42,
                 mixed_precision: bool = True,
                 label_smoothing: float = 0.0,
                 class_weight_power: float = 0.0,
                 class_counts=None,
                 channels_last: bool = False,
                 hyperparameters: dict | None = None):
        _set_seed(seed)
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(run_dir) if run_dir else None
        if self.run_dir:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.mixed_precision = bool(mixed_precision) and self.device == "cuda"
        self.channels_last = bool(channels_last)
        self.hyperparameters = dict(hyperparameters or {})

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(1, epochs))
        self.scaler = _make_scaler(self.mixed_precision)

        # Loss: CrossEntropy (+ trọng số lớp + label smoothing)
        weights = _class_weights(class_counts, class_weight_power)
        self.class_weights = weights.to(self.device) if weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights,
                                             label_smoothing=float(label_smoothing))

        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tb") if self.run_dir else None)
        self.best_f1 = -1.0
        self.bad_epochs = 0
        #: Lịch sử mỗi epoch — `tuner.py` đọc để chọn trial tốt nhất.
        self.history: list[dict] = []
        self.best_row: dict = {}

    # ----------------------------------------------------------------- vòng lặp
    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Đưa tensor về đúng layout của model (channels_last nếu bật)."""
        x = x.to(self.device, non_blocking=True)
        if self.channels_last and x.dim() == 4:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def train_one_epoch(self, epoch: int) -> float:
        """Train 1 epoch, trả về loss trung bình trên tập train."""
        self.model.train()
        total, n = 0.0, 0
        t0 = time.time()
        for batch in self.train_loader:
            x = self._prepare_input(_batch_input(batch))
            y = batch["label"].to(self.device, non_blocking=True)
            self.opt.zero_grad(set_to_none=True)
            with _autocast(self.mixed_precision):
                logits = self.model(x)
                loss = self.criterion(logits, y)
            self.scaler.scale(loss).backward()
            if self.grad_clip:
                self.scaler.unscale_(self.opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            total += float(loss.detach()) * len(y)
            n += len(y)
        self.sched.step()
        avg = total / max(1, n)
        logger.info(f"epoch={epoch} train_loss={avg:.4f} "
                    f"lr={self.opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.1f}s)")
        return avg

    @torch.no_grad()
    def validate(self) -> dict:
        """Đánh giá trên tập val -> dict metric (khoá tương thích ngược + mới)."""
        self.model.eval()
        all_pred, all_true, total, n = [], [], 0.0, 0
        for batch in self.val_loader:
            x = self._prepare_input(_batch_input(batch))
            y = batch["label"].to(self.device, non_blocking=True)
            with _autocast(self.mixed_precision):
                logits = self.model(x)
                loss = self.criterion(logits, y)
            total += float(loss.detach()) * len(y)
            n += len(y)
            all_pred += logits.argmax(dim=-1).cpu().tolist()
            all_true += y.cpu().tolist()
        acc = float(accuracy_score(all_true, all_pred))
        f1 = float(f1_score(all_true, all_pred, average="macro", zero_division=0))
        return {
            "loss": total / max(1, n),
            "acc": acc,
            "f1_macro": f1,
            # khoá mới — `tuner.py` / `tuning_report.py` dùng
            "val_loss": total / max(1, n),
            "val_acc": acc,
            "val_accuracy": acc,
            "val_f1_macro": f1,
        }

    # ----------------------------------------------------------------- lưu trữ
    def save_checkpoint(self, epoch: int, name: str):
        """Lưu checkpoint (khoá `model` để `load_model` nạp được)."""
        path = self.ckpt_dir / name
        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best_f1": self.best_f1,
        }, path)
        logger.info(f"saved {path}")
        return path

    def _write_epochs_csv(self):
        """Ghi `epochs.csv` cho `src/evaluation/visualize.py::plot_loss_curve`."""
        if not self.run_dir:
            return
        duong_dan = self.run_dir / "epochs.csv"
        with open(duong_dan, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "epoch", "train_loss", "val_loss", "val_acc", "val_f1_macro",
                "lr", "epoch_sec"])
            w.writeheader()
            for h in self.history:
                w.writerow({k: h.get(k, "") for k in w.fieldnames})

    def _write_metrics_json(self):
        """Ghi `metrics.json` (schema mà `tuning_report` + `visualize_html` đọc)."""
        if not self.run_dir:
            return
        payload = {
            "best": self.best_row,
            "history": self.history,
            "hyperparameters": self.hyperparameters,
            "seed": self.seed,
            "device": self.device,
            "num_epochs_run": len(self.history),
        }
        (self.run_dir / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ----------------------------------------------------------------- fit
    def fit(self) -> Path:
        """Train full, early stopping theo val F1-macro.

        Trả về đường dẫn checkpoint tốt nhất (`<ckpt_dir>/best.pt`).
        """
        best_path = self.ckpt_dir / "best.pt"
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            tr_loss = self.train_one_epoch(epoch)
            m = self.validate()
            epoch_sec = time.time() - t0

            logger.info(f"epoch={epoch} val_loss={m['val_loss']:.4f} "
                        f"acc={m['val_accuracy']:.4f} f1={m['val_f1_macro']:.4f}")

            if self.run_dir:
                self.writer.add_scalar("loss/train", tr_loss, epoch)
                self.writer.add_scalar("loss/val", m["val_loss"], epoch)
                self.writer.add_scalar("f1/val", m["val_f1_macro"], epoch)
                self.writer.add_scalar("acc/val", m["val_accuracy"], epoch)

            row = {
                "epoch": epoch,
                "train_loss": float(tr_loss),
                "val_loss": float(m["val_loss"]),
                "val_acc": float(m["val_acc"]),
                "val_accuracy": float(m["val_accuracy"]),
                "val_f1_macro": float(m["val_f1_macro"]),
                "lr": float(self.opt.param_groups[0]["lr"]),
                "epoch_sec": round(epoch_sec, 2),
            }
            self.history.append(row)

            self.save_checkpoint(epoch, "last.pt")
            if m["val_f1_macro"] > self.best_f1:
                self.best_f1 = m["val_f1_macro"]
                self.bad_epochs = 0
                self.best_row = dict(row)
                # lưu best bằng copy state để tránh ghi đè race
                torch.save(self.model.state_dict(), best_path.with_suffix(".state.pt"))
                self.save_checkpoint(epoch, "best.pt")
                logger.info(f"  -> best mới: val_f1_macro={self.best_f1:.4f}")
            else:
                self.bad_epochs += 1
                if self.bad_epochs >= self.patience:
                    logger.info(f"early stopping ở epoch {epoch} "
                                f"(best_f1={self.best_f1:.4f})")
                    break

        self._write_epochs_csv()
        self._write_metrics_json()
        self.writer.close()
        return best_path
