"""Hỗ trợ dữ liệu cho bước EVAL: dựng loader từ checkpoint, ghép cặp mặt-tiếng.

Nguyên tắc: **mọi thứ suy ra từ checkpoint**, không hardcode số lớc / mean / std.
- `num_classes` lấy từ shape của tensor đầu ra (`backbone.fc.1.weight` cho mặt,
  `head.5.weight` cho tiếng — đúng cấu trúc `FaceCNN`/`AudioCNN` trong `src/models.py`).
- `mean`/`std` lấy từ checkpoint (đã tính trên tập train lúc train).

Bổ sung cho bước 2.3 (ghép cặp face/audio cho fusion):
- `PairDataset` — ghép 2 mẫu mặt/tiếng **cùng nhãn** thành 1 cặp.
- `build_pair_loader` — DataLoader yield `(x_face, x_audio, y_face, y_audio)`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data import data_utils as du
from ..data.datasets import FaceDataset, AudioDataset
from ..models.architectures import AudioCNN, FaceCNN

__all__ = [
    "load_ckpt", "infer_num_classes", "build_branch_model", "make_eval_loader",
    "make_pairs", "load_branch_data", "predict_probs",
    "PairDataset", "build_pair_loader", "infer_data_root",
]


# ----------------------------------------------------------------- checkpoint
def load_ckpt(path, device="cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch cũ không có weights_only
        return torch.load(path, map_location=device)


def infer_num_classes(ckpt: dict) -> int:
    """Suy số lớp từ shape checkpoint (không hardcode 7 hay 10).

    Thứ tự ưu tiên: key `num_classes` trong ckpt -> shape tầng cuối.
    """
    n = ckpt.get("num_classes")
    if n:
        return int(n)

    state = ckpt.get("model", ckpt)
    # Mặt: FaceCNN.backbone.fc = Sequential(Dropout, Linear) -> Linear nằm ở index 1
    for key in ("backbone.fc.1.weight", "backbone.fc.weight"):
        if key in state:
            return int(state[key].shape[0])
    # Tiếng: AudioCNN.head = Sequential(Flatten, Dropout, Linear, ReLU, Dropout, Linear) -> index 5
    for key in ("head.5.weight", "head.4.weight", "head.2.weight"):
        if key in state:
            return int(state[key].shape[0])

    # Dò tên bất kỳ tensor 2D cuối cùng trong state dict
    last = None
    for k, v in state.items():
        if hasattr(v, "shape") and len(v.shape) == 2 and "num_batches" not in k:
            last = v
    if last is None:
        raise ValueError("Không suy được num_classes từ checkpoint.")
    return int(last.shape[0])


def build_branch_model(branch: str, ckpt: dict):
    """Dựng lại đúng kiến trúc từ cfg trong checkpoint và nạp trọng số."""
    n = infer_num_classes(ckpt)
    m_cfg = (ckpt.get("cfg") or {}).get("model") or {}
    if branch == "face":
        model = FaceCNN(num_classes=n, pretrained=False,
                        remove_maxpool=bool(m_cfg.get("remove_maxpool", False)),
                        input_size=int(m_cfg.get("input_size", 48)),
                        dropout=float(m_cfg.get("dropout", 0.0)))
    elif branch == "audio":
        model = AudioCNN(num_classes=n, dropout=float(m_cfg.get("dropout", 0.3)))
    else:
        raise ValueError(f"branch phải là 'face' hoặc 'audio', nhận {branch!r}")

    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    return model, n


# ----------------------------------------------------------------- loader
def _split_csv(splits_dir, branch: str, split: str) -> Path:
    if branch == "face":
        return Path(splits_dir) / f"face_{split}.csv"
    return Path(splits_dir) / f"audio_{split}_proc.csv"


def infer_data_root(csv_path, mel_paths=None) -> Path:
    """Suy `data_root` từ CSV (audio) — thư mục mà `mel_path` tương đối trỏ tới.

    Ví dụ: CSV ở `<root>/data/splits/audio_test_proc.csv`, `mel_path` =
    `data/processed/audio/test/x.npy` -> `data_root = <root>`.
    """
    csv_path = Path(csv_path).resolve()
    candidates = [csv_path.parent.parent.parent, csv_path.parent.parent,
                  csv_path.parent, Path.cwd()]
    seen = []
    for c in candidates:
        if c in seen:
            continue
        seen.append(c)
        if mel_paths:
            rel = str(mel_paths[0]).replace("\\", "/")
            for probe in (c / rel, c / "data" / rel):
                if probe.exists():
                    return c
        else:
            for probe in (c / "data" / "splits", c / "splits"):
                if probe.is_dir():
                    return c
    raise FileNotFoundError(
        f"Không suy được data_root từ {csv_path}. Hãy truyền --data-root thủ công.")


def make_eval_loader(branch: str, csv_path, data_root, num_classes: int, mean, std,
                     batch_size: int = 64, num_workers: int = 0, return_dataset: bool = False):
    """Dựng DataLoader cho 1 split test (không augment, shuffle=False)."""
    csv_path = Path(csv_path)
    if branch == "face":
        raw = du.load_face_split(csv_path, num_classes, cache_dir=None)
        key = "images"
    else:
        raw = du.load_audio_split(csv_path, data_root, num_classes, cache_dir=None)
        key = "mels"

    cls = FaceDataset if branch == "face" else AudioDataset
    ds = cls(raw[key], raw["labels"], mean, std, train=False, aug=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=False)
    meta = raw.get("meta")
    if return_dataset:
        return loader, raw["labels"], meta, ds
    return loader, raw["labels"], meta


def load_branch_data(branch: str, ckpt: dict, splits_dir, data_root, split="test",
                     batch_size: int = 64, num_workers: int = 0, return_dataset: bool = False):
    """Trả về (loader, labels, meta) cho 1 nhánh + 1 split."""
    n = infer_num_classes(ckpt)
    mean = float(ckpt.get("mean", 0.5 if branch == "face" else 0.0))
    std = float(ckpt.get("std", 0.5 if branch == "face" else 1.0))
    csv_path = _split_csv(splits_dir, branch, split)
    out = make_eval_loader(branch, csv_path, data_root, n, mean, std,
                           batch_size=batch_size, num_workers=num_workers,
                           return_dataset=return_dataset)
    if return_dataset:
        loader, labels, meta, ds = out
        return loader, labels, meta, n, mean, std, ds
    loader, labels, meta = out
    return loader, labels, meta, n, mean, std


# ----------------------------------------------------------------- ghép cặp
def make_pairs(y_face, y_audio, seed: int = 42):
    """Ghép mỗi mẫu mặt với 1 mẫu tiếng **cùng nhãn** (ngẫu nhiên, seed cố định).

    Vì ảnh mặt và âm thanh đến từ các bộ dữ liệu độc lập, KHÔNG thể ghép theo vị
    trí. Mỗi lớp có mặt ở cả hai bên sẽ lấy n = min(n_face, n_audio) cặp, không lặp
    mẫu trong mỗi bên.

    Lớp chỉ có ở một bên sẽ bị bỏ qua — danh sách đó được ghi ra để báo cáo.

    Trả về (idx_face, idx_audio, skipped) với skipped = dict{lớp: {face, audio}}.
    """
    y_face = np.asarray(y_face, dtype=np.int64)
    y_audio = np.asarray(y_audio, dtype=np.int64)
    rng = np.random.default_rng(seed)

    fi, ai = [], []
    skipped = {}
    for c in np.union1d(np.unique(y_face), np.unique(y_audio)):
        i = np.where(y_face == c)[0]
        j = np.where(y_audio == c)[0]
        if len(i) == 0 or len(j) == 0:
            skipped[int(c)] = {"face": int(len(i)), "audio": int(len(j)),
                               "reason": "thiếu ở một nhánh"}
            continue
        n = min(len(i), len(j))
        fi.append(rng.choice(i, n, replace=False))
        ai.append(rng.choice(j, n, replace=False))

    if not fi:
        raise ValueError("Không có lớp nào xuất hiện ở cả hai nhánh để ghép cặp.")
    return np.concatenate(fi), np.concatenate(ai), skipped


class PairDataset(Dataset):
    """Cặp (mặt, tiếng) cùng nhãn — nhãn 2 bên luôn bằng nhau theo construction."""

    def __init__(self, face_ds, audio_ds, idx_face, idx_audio):
        self.face_ds = face_ds
        self.audio_ds = audio_ds
        self.idx_face = np.asarray(idx_face, dtype=np.int64)
        self.idx_audio = np.asarray(idx_audio, dtype=np.int64)
        if len(self.idx_face) != len(self.idx_audio):
            raise ValueError("Số phần tử index mặt/tiếng phải bằng nhau.")

    def __len__(self):
        return len(self.idx_face)

    def __getitem__(self, k):
        xf, yf, _ = self.face_ds[int(self.idx_face[k])]
        xa, ya, _ = self.audio_ds[int(self.idx_audio[k])]
        return xf, xa, int(yf), int(ya)


def build_pair_loader(face_ds, audio_ds, idx_face, idx_audio, batch_size: int = 64,
                      num_workers: int = 0):
    """DataLoader cho cặp mặt-tiếng, yield `(x_face, x_audio, y_face, y_audio)`."""
    ds = PairDataset(face_ds, audio_ds, idx_face, idx_audio)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=False)


# ----------------------------------------------------------------- suy luận
@torch.no_grad()
def predict_probs(model, loader, device, use_amp: bool = False):
    """Chạy model trên loader, trả (probs [N,C] float32, labels [N] int64)."""
    model.eval()
    probs, labels = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        if use_amp and getattr(device, "type", "cpu") == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
        else:
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)
