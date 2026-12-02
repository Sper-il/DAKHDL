"""Vòng train chuẩn: config hóa, checkpoint best/last, early stopping, resume.

Tuân thủ `docs/training.md` + skill `ai-fusion-workflow/modules/training.md`:
  - config hoá toàn bộ (optimizer, lr, scheduler, batch, epochs, seed)
  - logging (không print) ra logs.txt + TensorBoard
  - checkpoint mỗi epoch, lưu optimizer/scheduler state để resume
  - early stopping theo val_f1_macro
  - gradient clipping
  - sanity check overfit 1 batch
  - sinh metrics.json + plots/loss_curve.png trong results/runs/<ts>/
"""
from __future__ import annotations

import copy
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


def set_seed(seed: int) -> None:
    """Co dinh seed cho Python, NumPy, Torch de run reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Reproducible cua DataLoader worker
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Trainer:
    """Train 1 nhanh (face hoac audio)."""

    def __init__(self, model: nn.Module, train_loader, val_loader,
                 lr: float = 3e-4, weight_decay: float = 1e-4,
                 epochs: int = 30, patience: int = 7,
                 grad_clip: float = 1.0, device: str | None = None,
                 ckpt_dir: str | Path = "models/checkpoints",
                 run_dir: str | Path | None = None,
                 seed: int = 42, mixed_precision: bool = True,
                 label_smoothing: float = 0.0,
                 class_weight_power: float = 0.0,
                 class_counts: list[int] | None = None,
                 channels_last: bool = False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        # channels_last: T4 tensor core chi hoat dong voi layout NHWC
        self.channels_last = bool(channels_last and self.device == "cuda")
        if self.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.seed = seed
        self.label_smoothing = float(label_smoothing)
        self.class_weight_power = float(class_weight_power)
        self.class_weights = self._build_class_weights(class_counts)

        set_seed(seed)

        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = Path(run_dir) if run_dir else None
        if self.run_dir:
            (self.run_dir / "plots").mkdir(parents=True, exist_ok=True)

        self.opt = torch.optim.AdamW(model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt,
                                                                 T_max=epochs)

        # --- mixed precision: dung API moi, tu tat khi khong co CUDA ---
        self.use_amp = bool(mixed_precision and self.device == "cuda")
        if self.use_amp:
            # GradScaler moi: chi hoat dong tren CUDA
            self.scaler = torch.amp.GradScaler("cuda")
            self.amp_dtype = torch.float16
        else:
            self.scaler = None
            self.amp_dtype = None

        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tb")
                                    if self.run_dir else None)
        self.criterion = self._loss_fn()
        self.best_f1 = -1.0
        self.bad_epochs = 0
        self.start_epoch = 1
        self.history: list[dict] = []

    # ---------------- helpers ----------------

    def _build_class_weights(self, class_counts) -> torch.Tensor | None:
        """Trọng số lớp = (1 / count) ** power, chuẩn hóa mean = 1.

        power = 0 -> None (không dùng trọng số, tức CrossEntropy thuần).
        """
        if self.class_weight_power <= 0 or not class_counts:
            return None
        counts = np.asarray(class_counts, dtype=np.float64)
        counts = np.clip(counts, 1.0, None)
        weights = (1.0 / counts) ** self.class_weight_power
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    def _loss_fn(self):
        """Loss train: CrossEntropy co trong so lop + label smoothing."""
        return nn.CrossEntropyLoss(
            weight=self.class_weights.to(self.device)
            if self.class_weights is not None else None,
            label_smoothing=self.label_smoothing)

    @torch.no_grad()
    def _predict(self, logits: torch.Tensor):
        return logits.argmax(dim=-1).cpu().tolist()

    @staticmethod
    def _get_x(batch) -> torch.Tensor:
        """Lay input tu batch: 'image' (mat) | 'mel' | 'waveform'."""
        for key in ("image", "mel", "waveform"):
            if key in batch:
                return batch[key]
        raise KeyError(f"Batch khong co input nao trong {list(batch.keys())}")

    def _autocast(self):
        """Context manager mixed precision (null-context khi khong dung)."""
        if self.use_amp:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return _nullcontext()

    # ---------------- resume ----------------

    def resume_from(self, ckpt_path: str | Path) -> int:
        """Resume tu checkpoint: load model + optimizer + scheduler + epoch.

        Tra ve epoch bat dau (tiep tuc).
        """
        path = Path(ckpt_path)
        if not path.exists():
            logger.warning(f"resume: khong tim thay {path}, bat dau tu epoch 1")
            return 1
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        if "opt" in ck:
            self.opt.load_state_dict(ck["opt"])
        if "sched" in ck:
            self.sched.load_state_dict(ck["sched"])
        self.best_f1 = float(ck.get("best_f1", -1.0))
        epoch = int(ck.get("epoch", 0))
        self.start_epoch = epoch + 1
        logger.info(f"resume tu {path} @ epoch {epoch} (best_f1={self.best_f1:.4f}), "
                    f"tiếp tục từ epoch {self.start_epoch}")
        return self.start_epoch

    # ---------------- train / validate ----------------

    def train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total, t0 = 0.0, time.time()
        n_batches = 0
        for batch in self.train_loader:
            x = self._get_x(batch)
            y = batch["label"]
            x, y = x.to(self.device, non_blocking=True), y.to(self.device,
                                                              non_blocking=True)
            if self.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            self.opt.zero_grad(set_to_none=True)
            with self._autocast():
                logits = self.model(x)
                loss = self.criterion(logits, y)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.grad_clip:
                    self.scaler.unscale_(self.opt)
                    nn.utils.clip_grad_norm_(self.model.parameters(),
                                             self.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.model.parameters(),
                                             self.grad_clip)
                self.opt.step()
            total += float(loss.detach())
            n_batches += 1
        self.sched.step()
        avg = total / max(1, n_batches)
        lr = self.opt.param_groups[0]["lr"]
        logger.info(f"epoch={epoch} train_loss={avg:.4f} lr={lr:.2e} "
                    f"({time.time() - t0:.1f}s)")
        return avg

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.eval()
        all_pred, all_true, total = [], [], 0.0
        n_batches = 0
        for batch in self.val_loader:
            x = self._get_x(batch)
            y = batch["label"]
            x = x.to(self.device, non_blocking=True)
            if self.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with self._autocast():
                logits = self.model(x)
                loss = self.criterion(logits, y.to(self.device))
            total += float(loss.detach())
            n_batches += 1
            all_pred += self._predict(logits)
            all_true += y.tolist()
        return {
            "loss": total / max(1, n_batches),
            "acc": accuracy_score(all_true, all_pred),
            "f1_macro": f1_score(all_true, all_pred, average="macro",
                                 zero_division=0),
        }

    # ---------------- checkpoint ----------------

    def save_checkpoint(self, epoch: int, name: str):
        path = self.ckpt_dir / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best_f1": self.best_f1,
            "seed": self.seed,
        }, tmp)
        tmp.replace(path)          # ghi atomic -> khong hong checkpoint khi bi kill
        logger.info(f"saved {path}")

    # ---------------- artifacts ----------------

    def _write_metrics(self) -> None:
        """Ghi metrics.json vao run dir (schema skill)."""
        if not self.run_dir:
            return
        best = max(self.history, key=lambda h: h["val_f1_macro"]) \
            if self.history else {}
        payload = {
            "history": self.history,
            "best": {
                "epoch": best.get("epoch"),
                "val_accuracy": best.get("val_acc"),
                "val_f1_macro": best.get("val_f1_macro"),
                "val_loss": best.get("val_loss"),
                "target": {"val_f1_macro": 0.60},
                "passed": bool(best.get("val_f1_macro", 0) >= 0.60),
            },
            "seed": self.seed,
            "device": self.device,
            "mixed_precision": self.use_amp,
            "n_parameters": sum(p.numel() for p in self.model.parameters()),
            "hyperparameters": {
                "learning_rate": self.opt.param_groups[0]["initial_lr"]
                if "initial_lr" in self.opt.param_groups[0]
                else self.opt.param_groups[0]["lr"],
                "weight_decay": self.opt.param_groups[0]["weight_decay"],
                "label_smoothing": self.label_smoothing,
                "class_weight_power": self.class_weight_power,
                "epochs": self.epochs,
                "patience": self.patience,
            },
        }
        (self.run_dir / "metrics.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _plot_loss_curve(self) -> None:
        """Ve loss curve + F1 curve vao run_dir/plots/."""
        if not self.run_dir or not self.history:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("thieu matplotlib -> bo qua loss curve")
            return

        ep = [h["epoch"] for h in self.history]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(ep, [h["train_loss"] for h in self.history], "o-",
                   label="train")
        ax[0].plot(ep, [h["val_loss"] for h in self.history], "s-",
                   label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
        ax[0].set_title("Loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(ep, [h["val_f1_macro"] for h in self.history], "o-",
                   color="steelblue", label="val F1-macro")
        ax[1].plot(ep, [h["val_acc"] for h in self.history], "s--",
                   color="tomato", label="val accuracy")
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("score")
        ax[1].set_ylim(0, 1.02); ax[1].set_title("Validation metrics")
        ax[1].legend(); ax[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.run_dir / "plots" / "loss_curve.png", dpi=120)
        plt.close()
        logger.info(f"loss curve -> {self.run_dir / 'plots' / 'loss_curve.png'}")

    # ---------------- main loop ----------------

    def fit(self) -> Path:
        """Train full, early stopping theo val_f1_macro. Tra ve best checkpoint."""
        best_path = self.ckpt_dir / "best.pt"
        for epoch in range(self.start_epoch, self.epochs + 1):
            tr_loss = self.train_one_epoch(epoch)
            m = self.validate()
            logger.info(f"epoch={epoch} val_loss={m['loss']:.4f} "
                        f"acc={m['acc']:.4f} f1={m['f1_macro']:.4f}")

            if self.run_dir:
                self.writer.add_scalar("loss/train", tr_loss, epoch)
                self.writer.add_scalar("loss/val", m["loss"], epoch)
                self.writer.add_scalar("f1/val", m["f1_macro"], epoch)
                self.writer.add_scalar("acc/val", m["acc"], epoch)
                self.writer.add_scalar(
                    "lr", self.opt.param_groups[0]["lr"], epoch)

            self.history.append({
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": m["loss"],
                "val_acc": m["acc"],
                "val_f1_macro": m["f1_macro"],
            })

            self.save_checkpoint(epoch, "last.pt")
            if m["f1_macro"] > self.best_f1:
                self.best_f1 = m["f1_macro"]
                self.bad_epochs = 0
                # luu best bang copy state de tranh ghi de race
                torch.save(copy.deepcopy(self.model.state_dict()),
                           best_path.with_suffix(".state.pt"))
                self.save_checkpoint(epoch, "best.pt")
            else:
                self.bad_epochs += 1
                if self.bad_epochs >= self.patience:
                    logger.info(f"early stopping o epoch {epoch} "
                                f"(best_f1={self.best_f1:.4f})")
                    break

            # Ghi artifact sau moi epoch -> an toan khi Colab bi kill
            self._write_metrics()
            self._plot_loss_curve()

        self._write_metrics()
        self._plot_loss_curve()
        self.writer.close()
        logger.info(f"train xong. best val_f1_macro={self.best_f1:.4f}")
        return best_path


class _nullcontext:
    """Context manager rong (thay the contextlib.nullcontext de tránh import)."""

    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False
