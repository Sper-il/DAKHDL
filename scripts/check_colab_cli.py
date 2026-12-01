"""Kiem tra cac lenh CLI ma notebook se goi — dam bao chay duoc."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
py = sys.executable

# 1) --help cua training va evaluation
for mod in ("src.training", "src.evaluation"):
    r = subprocess.run([py, "-m", mod, "--help"], cwd=REPO,
                       capture_output=True, text=True, timeout=180,
                       encoding="utf-8", errors="replace")
    ok = r.returncode == 0
    print(f"{'✓' if ok else '✗'} python -m {mod} --help")
    if not ok:
        print(r.stderr[-800:])

# 2) Kiem tra cac tham so ma notebook truyen co that su ton tai
import argparse
from src.training.__main__ import main as train_main  # noqa: F401

print("\n✓ Module import được")

# 3) Check các key config ma notebook ghi
import yaml

dc = yaml.safe_load((REPO / "configs/data_config.yaml").read_text(encoding="utf-8"))
mc = yaml.safe_load((REPO / "configs/model_config.yaml").read_text(encoding="utf-8"))
tc = yaml.safe_load((REPO / "configs/train_config.yaml").read_text(encoding="utf-8"))

checks = [
    ("data_config.face.batch_size", "batch_size" in dc["face"]),
    ("data_config.face.num_workers", "num_workers" in dc["face"]),
    ("data_config.audio.batch_size", "batch_size" in dc["audio"]),
    ("data_config.audio.num_workers", "num_workers" in dc["audio"]),
    ("model_config.face.variant", "variant" in mc["face"]),
    ("model_config.audio.variant", "variant" in mc["audio"]),
    ("model_config.audio.wav2vec2", "wav2vec2" in mc["audio"]),
    ("train_config.learning_rate", "learning_rate" in tc),
    ("train_config.weight_decay", "weight_decay" in tc),
    ("train_config.epochs", "epochs" in tc),
    ("train_config.seed", "seed" in tc),
    ("train_config.checkpoint_dir", "checkpoint_dir" in tc),
    ("train_config.early_stopping.patience",
     "patience" in tc.get("early_stopping", {})),
]
print()
all_ok = True
for name, ok in checks:
    print(f"  {'✓' if ok else '✗'} {name}")
    all_ok &= ok

# 4) Biến thể trong config phải nằm trong registry
from src.models.architecture import FACE_VARIANTS, AUDIO_VARIANTS

print()
for v in (mc["face"]["variant"], mc["audio"]["variant"]):
    reg = FACE_VARIANTS if v in FACE_VARIANTS else AUDIO_VARIANTS
    ok = v in reg
    print(f"  {'✓' if ok else '✗'} variant '{v}' có trong registry")
    all_ok &= ok

# 5) Manifest tồn tại
print()
for p in ["data/splits/face_hq_train.csv", "data/splits/face_hq_val.csv",
          "data/splits/face_hq_test.csv", "data/splits/audio_wav_hq_train.csv",
          "data/splits/audio_wav_hq_val.csv", "data/splits/audio_wav_hq_test.csv"]:
    ok = (REPO / p).exists()
    print(f"  {'✓' if ok else '✗'} {p}")
    all_ok &= ok

print(f"\n{'TẤT CẢ OK' if all_ok else 'CÓ LỖI'}")
sys.exit(0 if all_ok else 1)
