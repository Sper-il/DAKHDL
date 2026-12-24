"""Kiem tra mau file trong manifest co ton tai that tren dia + dung dinh dang."""
import csv
from pathlib import Path

CHECKS = [
    ("data/splits/face_hq_train.csv", ".png"),
    ("data/splits/face_hq_val.csv", ".png"),
    ("data/splits/face_hq_test.csv", ".png"),
    ("data/splits/audio_wav_hq_train.csv", ".wav"),
    ("data/splits/audio_wav_hq_val.csv", ".wav"),
    ("data/splits/audio_wav_hq_test.csv", ".wav"),
]

for csv_path, ext in CHECKS:
    root = Path(".")
    n = miss = wrong_ext = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n += 1
            p = root / row["filepath"]
            if not p.exists():
                miss += 1
            elif p.suffix != ext:
                wrong_ext += 1
    status = "OK" if (miss == 0 and wrong_ext == 0) else "LOI"
    print(f"{status:5} {csv_path:40} n={n:>6} thieu={miss} sai_ext={wrong_ext}")
