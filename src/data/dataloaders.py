"""DataLoader cho 2 nhánh mặt và tiếng.

Tối ưu cho Colab T4:
  - ``persistent_workers=True``: không spawn lại worker mỗi epoch
    (tiết kiệm ~2-5 s/epoch — đáng kể khi train 30 trial × 20 epoch).
  - ``prefetch_factor=4``: chuẩn bị sẵn batch kế tiếp trong RAM.
  - ``pin_memory=True``: chuyển CPU→GPU không chờ (kèm non_blocking=True).
"""
from torch.utils.data import DataLoader

from .audio_dataset import AudioDataset
from .face_dataset import FaceDataset


def _loader_kwargs(num_workers: int, persistent: bool) -> dict:
    """Tham số DataLoader tối ưu, tự tắt khi num_workers=0."""
    import torch

    if num_workers <= 0:
        return {"pin_memory": False}
    kwargs = {"persistent_workers": persistent, "prefetch_factor": 4}
    # pin_memory chỉ hữu ích khi có CUDA
    kwargs["pin_memory"] = torch.cuda.is_available()
    return kwargs


def build_face_loader(csv_path: str, batch_size: int = 64, shuffle: bool = True,
                      num_workers: int = 4, transform=None,
                      persistent_workers: bool = True,
                      num_classes: int | None = None) -> DataLoader:
    ds = FaceDataset(csv_path, transform=transform, num_classes=num_classes)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers,
                      **_loader_kwargs(num_workers, persistent_workers))


def build_audio_loader(csv_path: str, batch_size: int = 32, shuffle: bool = True,
                       num_workers: int = 4, transform=None,
                       mode: str = "mel", waveform_sec: float = 1.0,
                       persistent_workers: bool = True,
                       num_classes: int | None = None) -> DataLoader:
    """`mode='waveform'` cho Wav2Vec2 (nhận waveform thô thay vì mel)."""
    ds = AudioDataset(csv_path, transform=transform, mode=mode,
                      waveform_sec=waveform_sec, num_classes=num_classes)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers,
                      **_loader_kwargs(num_workers, persistent_workers))
