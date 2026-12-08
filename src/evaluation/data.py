"""Hỗ trợ dữ liệu cho bước EVAL: dựng loader từ checkpoint, ghép cặp mặt-tiếng.

Nguyên tắc: **mọi thứ suy ra từ checkpoint**, không hardcode số lớc / mean / std.
- `num_classes` lấy từ shape của tensor đầu ra (`backbone.fc.1.weight` cho mặt,
  `head.5.weight` cho tiếng — đúng cấu trúc `FaceCNN`/`AudioCNN`).
- `mean`/`std` lấy từ checkpoint nếu có; nếu không thì đọc từ
  `configs/model_config.yaml` (chuẩn hoá ảnh xám: mean 0,4597 / std 0,2667;
  mel: mean -58,3231 / std 21,0296).

Bổ sung cho bước ghép cặp face/audio cho fusion:
- `PairDataset` — ghép 2 mẫu mặt/tiếng **cùng nhãn** thành 1 cặp.
- `build_pair_loader` — DataLoader yield `(x_face, x_audio, y_face, y_audio)`.

⚠️ Dùng **API hiện hành** (`src.data.dataloaders.build_*_loader` +
`src.models.architecture.build_model`) chứ không dùng API legacy
(`TapDuLieuKhuonMat` / `load_face_split`) — đã bị gỡ.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data.dataloaders import build_audio_loader, build_face_loader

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
    """Dựng lại đúng kiến trúc từ checkpoint rồi nạp trọng số.

    Ưu tiên `src.models.architecture.build_model` (có hỗ trợ `variant`,
    đúng cấu trúc state_dict của project). Nếu checkpoint không có `cfg`,
    dùng cấu hình trong `configs/model_config.yaml`.
    """
    from ..models.architecture import build_model

    n = infer_num_classes(ckpt)
    cfg = ckpt.get("cfg") or {}
    m_cfg = (cfg.get("model") or {}) if isinstance(cfg, dict) else {}

    variant = m_cfg.get("variant")
    dropout = m_cfg.get("dropout")
    input_size = m_cfg.get("input_size")
    if variant is None or dropout is None or input_size is None:
        mc = {}
        cfg_file = Path(__file__).resolve().parents[2] / "configs" / "model_config.yaml"
        if cfg_file.is_file():
            import yaml
            mc = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
        b = mc.get(branch) or {}
        variant = variant or b.get("variant")
        dropout = dropout if dropout is not None else b.get("dropout", 0.0)
        input_size = input_size if input_size is not None else b.get("input_size", 48)

    model = build_model(branch, variant=variant, num_classes=n,
                        pretrained=False, dropout=float(dropout or 0.0),
                        input_size=int(input_size or 48))

    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    return model, n


# ----------------------------------------------------------------- loader
def _split_csv(splits_dir, branch: str, split: str) -> Path:
    """Dò file CSV của 1 split trong `splits_dir` theo các quy ước tên phổ biến.

    Mặt   : `face_{split}.csv`, `face_{split}_proc.csv`, `face_10k_{split}.csv`
    Tiếng : `audio_{split}_proc.csv`, `audio_{split}.csv`,
            `audio_wav_10k_{split}.csv`, `audio_wav_hq_{split}.csv`
    """
    splits_dir = Path(splits_dir)
    if branch == "face":
        names = [f"face_{split}.csv", f"face_{split}_proc.csv",
                 f"face_10k_{split}.csv", f"face_hq_{split}.csv"]
    else:
        names = [f"audio_{split}_proc.csv", f"audio_{split}.csv",
                 f"audio_wav_10k_{split}.csv", f"audio_wav_hq_{split}.csv",
                 f"audio_hq_{split}.csv"]
    for name in names:
        p = splits_dir / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Không tìm thấy CSV split '{split}' cho nhánh {branch} trong {splits_dir}. "
        f"Đã thử: {', '.join(names)}")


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
        from ..data.transforms import build_val_face_transform
        loader = build_face_loader(csv_path, batch_size=batch_size, shuffle=False,
                                   num_workers=num_workers,
                                   transform=build_val_face_transform(),
                                   num_classes=num_classes)
    else:
        loader = build_audio_loader(csv_path, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, mode="mel",
                                    num_classes=num_classes)

    # Nhãn + metadata lấy từ CSV (đã lọc theo num_classes)
    import pandas as pd
    df = pd.read_csv(csv_path)
    label_col = "label" if "label" in df.columns else "emotion"
    df = df[df[label_col] < num_classes].reset_index(drop=True)
    labels = df[label_col].to_numpy(dtype=np.int64)
    meta = df.drop(columns=[c for c in ("label", "emotion") if c in df.columns], errors="ignore")

    if return_dataset:
        return loader, labels, meta, loader.dataset
    return loader, labels, meta


def load_branch_data(branch: str, ckpt: dict, splits_dir, data_root, split="test",
                     batch_size: int = 64, num_workers: int = 0, return_dataset: bool = False,
                     csv_path=None):
    """Trả về (loader, labels, meta) cho 1 nhánh + 1 split.

    `csv_path` — nếu có, dùng luôn (đường dẫn đã resolve từ CLI).
    Nếu không, tự dò trong `splits_dir` theo các quy ước tên file phổ biến.
    """
    n = infer_num_classes(ckpt)
    if csv_path is None:
        csv_path = _split_csv(splits_dir, branch, split)
    out = make_eval_loader(branch, Path(csv_path), data_root, n, 0.5, 1.0,
                           batch_size=batch_size, num_workers=num_workers,
                           return_dataset=return_dataset)
    if return_dataset:
        loader, labels, meta, ds = out
        return loader, labels, meta, n, ds
    loader, labels, meta = out
    return loader, labels, meta, n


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


def _unpack(item):
    """Tách (input, label) từ 1 mẫu — hỗ trợ dict và tuple.

    Dataset hiện hành trả dict `{"image"/"mel": tensor, "label": tensor}`;
    dataset legacy trả tuple `(x, y)` hoặc `(x, y, index)`.
    """
    if isinstance(item, dict):
        x = item.get("image")
        if x is None:
            x = item.get("mel")
        if x is None:
            x = item.get("waveform")
        y = item.get("label")
        return x, y
    return item[0], item[1]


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
        xf, yf = _unpack(self.face_ds[int(self.idx_face[k])])
        xa, ya = _unpack(self.audio_ds[int(self.idx_audio[k])])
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
    """Chạy model trên loader, trả (probs [N,C] float32, labels [N] int64).

    Hỗ trợ cả 2 kiểu batch:
      - dict `{"image"/"mel": tensor, "label": tensor}` (dataset hiện hành)
      - tuple `(x, y)` (dataset legacy)
    """
    model.eval()
    probs, labels = [], []
    for batch in loader:
        if isinstance(batch, dict):
            x = batch.get("image")
            if x is None:
                x = batch.get("mel")
            y = batch.get("label")
        else:
            x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        if use_amp and getattr(device, "type", "cpu") == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
        else:
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)
