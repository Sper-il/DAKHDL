"""Cấu hình tiền xử lý dữ liệu (áp dụng đặc tả mục 3.5 của Các bước EDA).

Mọi tham số cố định của bước tiền xử lý nằm ở đây để pipeline lặp lại được
và để báo cáo đầu ra ghi đúng cấu hình đã dùng.
"""

from __future__ import annotations

from pathlib import Path

from ..common import EMOTIONS, RAW, ROOT

PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = ROOT / "results" / "eda" / "splits"
CASCADE_PATH = ROOT / "haarcascade_frontalface_default.xml"

DATASETS = ["face_train", "face_test", "audio_train", "audio_test"]
IMAGE_DATASETS = ["face_train", "face_test"]
AUDIO_DATASETS = ["audio_train", "audio_test"]
# Nhãn -> chỉ số lớp dùng cho mọi model về sau (đúng thứ tự EMOTIONS của EDA).
LABEL_TO_INDEX = {name: i for i, name in enumerate(EMOTIONS)}

# --- Ảnh ---
IMAGE_SIZE = 224                     # resize về 224x224 sau khi crop khuôn mặt
FACE_EXPAND_RATIO = 0.20             # (đã thay bằng khung vuông bên dưới; giữ lại để tương thích ngược)
FACE_SQUARE_FACTOR = 1.4             # cạnh khung vuông = 1,4 x cạnh lớn nhất của hộp mặt phát hiện được
FALLBACK_CENTER_RATIO = 0.90         # khi Haar trượt: center-crop vuông cạnh bằng 90% cạnh ngắn nhất
HAAR_MIN_FACE = (20, 20)             # minSize cho ảnh 48x48 của FER+ vẫn phát hiện được
RGB_MEAN_255 = (0.0, 0.0, 0.0)       # placeholder, giá trị thật tính trên train split khi chạy

# --- Âm thanh ---
AUDIO_SAMPLE_RATE = 16000            # resample mọi file về 16 kHz
AUDIO_SECONDS = 3.0                  # center-crop / zero-pad về đúng 3 giây
AUDIO_N_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_SECONDS)  # 48_000 mẫu
TRIM_FRAME_MS = 20                   # khung RMS 20 ms để cắt khoảng lặng biên
TRIM_THRESHOLD_DBFS = -40.0          # khung dưới -40 dBFS coi là im lặng
TRIM_PAD_MS = 100                    # giữ đệm 100 ms hai đầu sau khi trim
TARGET_RMS_DBFS = -20.0              # chuẩn hóa RMS của từng utterance về -20 dBFS
PEAK_CAP_DBFS = -1.0                 # tránh clipping: peak không vượt -1 dBFS

# Log-mel spectrogram (đầu vào của model âm thanh)
MEL_N_FFT = 1024
MEL_HOP_LENGTH = 256
MEL_N_MELS = 64
MEL_FMIN = 50.0
MEL_FMAX = 8000.0

# Tham chiếu ImageNet (chỉ ghi vào stats.json để loader lựa chọn khi dùng backbone pretrained).
IMAGENET_MEAN_01 = (0.485, 0.456, 0.406)
IMAGENET_STD_01 = (0.229, 0.224, 0.225)

PREPROCESS_SPEC_VERSION = "eda-3.5-v2-square-crop"


def manifest_path(dataset: str, splits_dir: Path = SPLITS_DIR) -> Path:
    return splits_dir / f"{dataset}_manifest.csv"


def dataset_output_dir(dataset: str, out_dir: Path = PROCESSED_DIR) -> Path:
    return out_dir / dataset
