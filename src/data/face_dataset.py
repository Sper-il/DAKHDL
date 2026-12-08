"""Dataset nhánh mặt FER2013: ảnh xám 48x48."""
import logging
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


logger = logging.getLogger(__name__)

EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _resolve_path(raw: str) -> str:
    """Chuẩn hóa đường dẫn ảnh để chạy được trên mọi OS (Windows / Linux / Colab).

    Manifest có thể chứa đường dẫn tuyệt đối sinh trên Windows
    (``E:/DAKHDL/data/processed/...``) nhưng chạy trên Colab (Linux) sẽ
    không tồn tại -> thử lại theo đường dẫn tương đối.

    Logic giống hệt ``src/data/audio_dataset.py::AudioDataset._resolve_path``.
    """
    p = Path(str(raw))
    if p.exists():
        return str(p)
    posix = str(raw).replace("\\", "/")
    for marker in ("/data/", "data/"):
        idx = posix.rfind(marker)
        if idx >= 0:
            cand = Path(posix[idx + 1:])
            if cand.exists():
                return str(cand)
    try:
        cand = Path.cwd() / p.name
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    return str(p)


class FaceDataset(Dataset):
    """Đọc ảnh mặt đã xử lý hoặc parse trực tiếp từ fer2013.csv.

    Output mỗi mẫu: ``{'image': tensor [1,48,48], 'label': int}``.
    """

    def __init__(self, csv_path: str | Path, transform=None,
                 num_classes: int | None = None):
        self.df = pd.read_csv(csv_path)
        if "pixels" in self.df.columns:
            # Định dạng FER2013 gốc: cột emotion,pixels[,Usage]
            self._mode = "pixels"
        else:
            # Định dạng sau xử lý: cột filepath,label
            self._mode = "files"
        self.transform = transform
        # Thang 7 lớp của project: bỏ mẫu thuộc lớp mở rộng
        # (contempt/boredom/excited = 7/8/9) — model chỉ có 7 đầu ra.
        if num_classes is not None and "label" in self.df.columns:
            n_truoc = len(self.df)
            self.df = self.df[self.df["label"] < num_classes].reset_index(drop=True)
            n_sau = len(self.df)
            if n_sau != n_truoc:
                logger.info("[face] lọc %d -> %d mẫu (bỏ lớp >= %d)",
                            n_truoc, n_sau, num_classes)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if self._mode == "pixels":
            pixels = [int(v) for v in str(row["pixels"]).split()]
            image = Image.new("L", (48, 48))
            image.putdata(pixels)
            label_key = "emotion" if "emotion" in row.index else "label"
            label = int(row[label_key])
        else:
            image = Image.open(_resolve_path(row["filepath"])).convert("L")
            label = int(row["label"])
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Mặc định: về tensor [1,48,48], chuẩn hóa mean 0.5 std 0.5
            import torchvision.transforms as T
            image = T.Compose([T.Resize((48, 48)), T.ToTensor(), T.Normalize([0.5], [0.5])])(image)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}
