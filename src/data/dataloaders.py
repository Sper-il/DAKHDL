"""DataLoader cho 2 nhánh mặt và tiếng."""
from torch.utils.data import DataLoader
from .face_dataset import FaceDataset
from .audio_dataset import AudioDataset


def build_face_loader(csv_path: str, batch_size: int = 64, shuffle: bool = True,
                      num_workers: int = 4, transform=None) -> DataLoader:
    ds = FaceDataset(csv_path, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


def build_audio_loader(csv_path: str, batch_size: int = 32, shuffle: bool = True,
                       num_workers: int = 4, transform=None,
                       mode: str = "mel", waveform_sec: float = 1.0) -> DataLoader:
    """`mode='waveform'` cho Wav2Vec2 (nhận waveform thô thay vì mel)."""
    ds = AudioDataset(csv_path, transform=transform, mode=mode,
                      waveform_sec=waveform_sec)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)
