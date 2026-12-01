"""Mo phong moi truong Colab: chay cac o notebook theo thu tu (khong GPU).

Chay: python scripts/check_notebooks_exec.py

- Tao thu muc gia lap /content/DAKHDL (trong repo, dung bien REPO_OVERRIDE)
- Chay tung code cell, bo qua o can tai tai nguyen (clone, drive, upload)
- Danh gia bien tu moi cell (exec) de o sau dung bien o truoc
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB_DIR = REPO / "notebooks"

# ---- mock google.colab ----
colab = types.ModuleType("google.colab")


def _fake_drive_mount(*a, **k):
    print("   [mock] drive.mount()")


def _fake_files_upload(*a, **k):
    print("   [mock] files.upload() -> {} (bo qua)")
    return {}


def _fake_files_download(*a, **k):
    print("   [mock] files.download()")


class _F:
    upload = staticmethod(_fake_files_upload)
    download = staticmethod(_fake_files_download)


colab.drive = types.SimpleNamespace(mount=_fake_drive_mount)
colab.files = _F
sys.modules["google.colab"] = colab

# ---- mock: bo qua cac o can tai tai nguyen / lau ----
SKIP_MARKERS = [
    "!git clone", "!pip install", "!kaggle",
    "drive.mount", "colab_files.upload", "files.upload",
    "copy_from_drive()", "download_mead",
    'os.environ["PYTHONPATH"]',   # cell setup — REPO da fix trong test
]

# Chay that (train/eval) — de biet loi that ch khong bi bo qua
RUN_REAL = os.environ.get("RUN_REAL", "0") == "1"

GLOBALS = {
    "REPO": REPO,
    "LABELS": ["angry", "disgust", "fear", "happy", "sad", "surprise",
               "neutral", "contempt", "boredom", "excited"],
    "MODE": "drive",
    "VARIANT": "resnet50_gray",
    "EPOCHS": 1,
    "BATCH_SIZE": 8,
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-4,
    "SEED": 42,
    "SAVE_TO_DRIVE": False,
    "RESUME": False,
    "DRIVE_DATA_DIR": "DAKHDL",
    "DRIVE_OUT_DIR": "DAKHDL_runs",
    "DRIVE_ROOT": REPO / "_fake_drive",
    "DRIVE_DATA": REPO / "_fake_drive" / "DAKHDL",
    "DRIVE_OUT": REPO / "_fake_drive" / "DAKHDL_runs",
    "__name__": "__main__",
}

# import stdlib vao GLOBALS de moi cell dung duoc
import importlib  # noqa: E402

for _m in ("os", "sys", "shutil", "subprocess", "time", "json", "math", "re",
           "pathlib", "collections", "pandas", "numpy", "torch", "yaml",
           "matplotlib", "sklearn"):
    try:
        GLOBALS[_m] = importlib.import_module(_m)
    except ImportError:
        pass
GLOBALS["Path"] = Path


def run_notebook(path: Path) -> bool:
    print(f"\n{'=' * 70}\n{path.name}\n{'=' * 70}")
    nb = json.loads(path.read_text(encoding="utf-8"))
    g = dict(GLOBALS)
    g["DRIVE_OUT"].mkdir(parents=True, exist_ok=True)

    ok_all = True
    n_run = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if any(m in src for m in SKIP_MARKERS):
            print(f"  cell {i:>2} ⏭  bỏ qua (cần tài nguyên ngoài)")
            continue
        # Train/eval that — chi khi RUN_REAL=1 (lau)
        if not RUN_REAL and ("subprocess.run(train_cmd" in src
                              or "subprocess.run(eval_cmd" in src):
            print(f"  cell {i:>2} ⏭  bỏ qua (train/eval thật — đặt RUN_REAL=1)")
            continue
        n_run += 1
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
            print(f"  cell {i:>2} ✅")
        except SystemExit as e:
            if e.code:
                print(f"  cell {i:>2} ❌ SystemExit: {e.code}")
                ok_all = False
                break
        except Exception as e:
            print(f"  cell {i:>2} ❌ {type(e).__name__}: {e}")
            import traceback
            for ln in traceback.format_exc().split("\n")[-6:]:
                print("        " + ln)
            ok_all = False
            break
    print(f"\n  → chạy {n_run} cell, kết quả: "
          f"{'TẤT CẢ OK' if ok_all else 'CÓ LỖI'}")
    return ok_all


def main():
    ok = True
    for name in ("train_face_colab.ipynb", "train_audio_colab.ipynb"):
        p = NB_DIR / name
        if not p.exists():
            print(f"✗ thiếu {p}")
            ok = False
            continue
        ok &= run_notebook(p)
    print(f"\n{'=' * 70}")
    print("KẾT QUẢ:", "TẤT CẢ OK" if ok else "CÓ LỖI")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
