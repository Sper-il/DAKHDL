"""Mo phong moi truong Colab: chay cac o notebook TUNING theo thu tu (khong GPU).

Chay: python scripts/check_tuning_notebooks_exec.py

Mock:
  - google.colab (drive.mount, files.upload/download)
  - bo qua o tai data.7z / clone / pip
  - train that chi chay voi subset nho (RUN_REAL=1 de chay that)

Bien GLOBALS phai khop voi o CAU HINH trong notebook.
"""
from __future__ import annotations

import importlib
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

# ---- IPython: dung ban that neu co (matplotlib goi IPython.version_info) ----
try:
    import IPython  # noqa: F401
    import IPython.display  # noqa: F401
except ImportError:
    ipy = types.ModuleType("IPython")
    ipy_display = types.ModuleType("IPython.display")
    ipy_display.display = lambda *a, **k: None
    ipy_display.HTML = lambda s: s
    ipy.display = ipy_display
    ipy.get_ipython = lambda *a, **k: None
    ipy.version_info = types.SimpleNamespace(
        major=8, minor=0, micro=0, releaselevel="final", serial=0)
    sys.modules.setdefault("IPython", ipy)
    sys.modules["IPython.display"] = ipy_display

SKIP_MARKERS = [
    "!pip install",
    "!git clone",
    "git clone",
    "git\", \"-C\"",
    "gdown.download",
    "urllib.request.urlretrieve",
    "subprocess.run(\n        [\"7z\"",
    "\"7z\", \"x\"",
    "drive.mount('/content/drive')",
    "colab_files.upload",
    "os.environ[\"PYTHONPATH\"]",   # cell setup — REPO da fix trong test
    "from google.colab import drive",
    "if download_archive():",      # o tai data.7z that
]

RUN_REAL = os.environ.get("RUN_REAL", "0") == "1"

# Ghi de CSV bang subset nho de test nhanh tren CPU
SUBSET = os.environ.get("SUBSET", "1") == "1"
SUBSET_DIR = REPO / "results" / "_e2e_tuning" / "nb_subset"


def _make_subset() -> dict:
    """Tao manifest nho (40 train / 20 val) cho moi nhanh."""
    import pandas as pd
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for branch, (tr, va) in {
        "face": ("data/splits/face_hq_train.csv",
                 "data/splits/face_hq_val.csv"),
        "audio": ("data/splits/audio_wav_hq_train.csv",
                  "data/splits/audio_wav_hq_val.csv"),
    }.items():
        for name, src, n in (("train", tr, 40), ("val", va, 20)):
            dst = SUBSET_DIR / f"{branch}_{name}.csv"
            if not dst.exists():
                df = pd.read_csv(REPO / src)
                label_col = "label" if "label" in df.columns else "emotion"
                try:
                    df = df.groupby(label_col, group_keys=False).head(
                        max(1, n // df[label_col].nunique()))
                except Exception:
                    df = df.head(n)
                df.to_csv(dst, index=False)
            out[(branch, name)] = str(dst).replace("\\", "/")
    return out


SUBSETS = _make_subset() if SUBSET else {}

GLOBALS = {
    "REPO": REPO,
    "LABELS": ["angry", "disgust", "fear", "happy", "sad", "surprise",
               "neutral", "contempt", "boredom", "excited"],
    "BRANCH": "face",
    "TUNING_VARIANT": "resnet18_gray",
    "BATCH_SIZE": 8,
    "N_TRIALS": 2,
    "TRIAL_EPOCHS": 1,
    "TRIAL_PATIENCE": 1,
    "COMPARE_VARIANTS": False,
    "VARIANT_EPOCHS": 1,
    "FINAL_EPOCHS": 2,
    "FINAL_PATIENCE": 1,
    "SEED": 42,
    "NUM_WORKERS": 0,
    "SAVE_TO_DRIVE": False,
    "DRIVE_FILE_ID": "1KjE-KHDtUyUiZhSKDv-ULnTWt72LVxCo",
    "DRIVE_OUT_DIR": "DAKHDL_runs",
    "__name__": "__main__",
}

for _m in ("os", "sys", "shutil", "subprocess", "time", "json", "math", "re",
           "pathlib", "collections", "pandas", "numpy", "torch", "yaml",
           "matplotlib", "matplotlib.pyplot", "sklearn", "csv"):
    try:
        GLOBALS[_m] = importlib.import_module(_m)
    except ImportError:
        pass
GLOBALS["Path"] = Path


def run_notebook(path: Path) -> bool:
    print(f"\n{'=' * 70}\n{path.name}\n{'=' * 70}")
    nb = json.loads(path.read_text(encoding="utf-8"))
    g = dict(GLOBALS)

    # Tu chon CSV theo nhanh + subset nho (neu SUBSET=1)
    branch = "face" if "face" in path.name else "audio"
    g["BRANCH"] = branch
    g["TUNING_VARIANT"] = ("resnet18_gray" if branch == "face"
                           else "cnn_mel_4blocks")
    if SUBSET:
        g["TRAIN_CSV"] = SUBSETS[(branch, "train")]
        g["VAL_CSV"] = SUBSETS[(branch, "val")]

    ok_all = True
    n_run = n_skip = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if any(m in src for m in SKIP_MARKERS):
            print(f"  cell {i:>2} ⏭  bỏ qua (cần tài nguyên ngoài)")
            n_skip += 1
            continue
        # O kiem tra du lieu: ghi de CSV bang subset
        if SUBSET and 'TRAIN_CSV = "' in src:
            src = src.replace(
                'TRAIN_CSV = "data/splits/face_hq_train.csv"',
                f'TRAIN_CSV = "{g["TRAIN_CSV"]}"')
            src = src.replace(
                'TRAIN_CSV = "data/splits/audio_wav_hq_train.csv"',
                f'TRAIN_CSV = "{g["TRAIN_CSV"]}"')
            src = src.replace(
                'VAL_CSV = "data/splits/face_hq_val.csv"',
                f'VAL_CSV = "{g["VAL_CSV"]}"')
            src = src.replace(
                'VAL_CSV = "data/splits/audio_wav_hq_val.csv"',
                f'VAL_CSV = "{g["VAL_CSV"]}"')
            src = src.replace(
                'TEST_CSV = "data/splits/face_hq_test.csv"',
                f'TEST_CSV = "{g["VAL_CSV"]}"')
            src = src.replace(
                'TEST_CSV = "data/splits/audio_wav_hq_test.csv"',
                f'TEST_CSV = "{g["VAL_CSV"]}"')
            # manifest có cache mel (audio) — dùng bản gốc
            src = src.replace(
                'MEL_MANIFESTS = {',
                'MEL_MANIFESTS = {')
        # O cau hinh: giam epoch/trial de test nhanh tren CPU
        if SUBSET and "N_TRIALS = " in src:
            src = src.replace("N_TRIALS = 30", "N_TRIALS = 2")
            src = src.replace("N_TRIALS = 20", "N_TRIALS = 2")
            src = src.replace("TRIAL_EPOCHS = 20", "TRIAL_EPOCHS = 1")
            src = src.replace("TRIAL_PATIENCE = 10", "TRIAL_PATIENCE = 1")
            src = src.replace("VARIANT_EPOCHS = 5", "VARIANT_EPOCHS = 1")
            src = src.replace("FINAL_EPOCHS = 40", "FINAL_EPOCHS = 2")
            src = src.replace("FINAL_PATIENCE = 10", "FINAL_PATIENCE = 1")
            src = src.replace("BATCH_SIZE = 64", "BATCH_SIZE = 8")
            src = src.replace("BATCH_SIZE = 32", "BATCH_SIZE = 8")
            src = src.replace("NUM_WORKERS = 2", "NUM_WORKERS = 0")
            src = src.replace("COMPARE_VARIANTS = True",
                              "COMPARE_VARIANTS = False")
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
            for ln in traceback.format_exc().split("\n")[-8:]:
                print("        " + ln)
            ok_all = False
            break
    print(f"\n  → chạy {n_run} cell (bỏ qua {n_skip}), kết quả: "
          f"{'TẤT CẢ OK' if ok_all else 'CÓ LỖI'}")
    return ok_all


def main():
    ok = True
    for name in ("tune_face_colab.ipynb", "tune_audio_colab.ipynb"):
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
