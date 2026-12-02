"""Sinh lai 2 notebook Colab tu template — dam bao noi dung khop code hien tai.

Chay: python scripts/build_colab_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks"

# ---------------------------------------------------------------- helpers

def md(*lines: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def code(*lines: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def save(name: str, cells: list[dict]) -> Path:
    nb = {
        "cells": cells,
        "metadata": {
            "colab": {"name": name, "provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    p = NB / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  ✓ {p.relative_to(REPO)} ({len(cells)} cell)")
    return p


# ---------------------------------------------------------------- shared

CELL_SETUP = code(
    """import os, sys, shutil, subprocess, time, json, math, re
from pathlib import Path

REPO = Path("/content/DAKHDL")
os.environ["PYTHONPATH"] = str(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))""",
)

CELL_PIP = code(
    """# Cài đặt thư viện (chạy 1 lần đầu, ~2-3 phút)
!pip install -q --upgrade pip
!pip install -q torch torchvision torchaudio transformers albumentations opencv-python librosa soundfile scikit-learn matplotlib pandas pyyaml tensorboard kagglehub huggingface_hub datasets""",
)

CELL_GPU = code(
    """import torch
print(f"torch: {torch.__version__}")
print(f"CUDA khả dụng: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}")
    print(f"VRAM: {p.total_memory/1e9:.1f} GB")
    print(f"CUDA version: {torch.version.cuda}")
else:
    print("⚠️ KHÔNG CÓ GPU — train sẽ chậm ~50 lần.")
    print("   Bật GPU: Runtime → Change runtime type → T4 GPU")""",
)

CELL_CLONE = code(
    """# Clone repo (hoac pull neu da co)
if (REPO / "src").exists():
    print("Repo đã tồn tại — pull bản mới...")
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=False)
else:
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/Sper-il/DAKHDL.git",
         str(REPO)], capture_output=True, text=True)
    print(r.stdout, r.stderr)

assert (REPO / "src").exists(), "❌ Clone repo thất bại — kiểm tra mạng"
print("✅ Repo sẵn sàng")""",
)

# Khối tự tìm thư mục cha (repo) và thêm vào sys.path.
# Chèn vào đầu mọi cell có `from src.` để chạy cell lẻ cũng không bị
# ModuleNotFoundError: No module named 'src'.
CELL_PATHFIX = code(
    """# --- chống "No module named 'src'" khi chạy cell lẻ ---
import os as _os, sys as _sys
_here = _os.getcwd()
_cands = [_os.path.join(_here, '..'), _here,
           '/content/DAKHDL', '/content/e-DAKHDL', '/content/emotion-fusion']
for _c in _cands:
    if _os.path.isdir(_os.path.join(_c, 'src')):
        if _c not in _sys.path:
            _sys.path.insert(0, _c)
        break""",
)

CELL_DRIVE = code(
    """# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

DRIVE_ROOT = Path("/content/drive/MyDrive")
DRIVE_DATA = DRIVE_ROOT / DRIVE_DATA_DIR   # nguồn dữ liệu đã zip
DRIVE_OUT = DRIVE_ROOT / DRIVE_OUT_DIR     # nơi lưu checkpoint
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
print(f"📁 Drive: {DRIVE_DATA}")
print(f"💾 Output: {DRIVE_OUT}")""",
)

CELL_COPY = code(
    """def copy_from_drive() -> bool:
    \"\"\"Copy data/processed + data/splits từ Drive vào repo.\"\"\"
    ok = True
    for sub in ("data/processed", "data/splits"):
        src = DRIVE_DATA / sub
        dst = REPO / sub
        if not src.exists():
            print(f"  ✗ Không thấy {src}")
            ok = False
            continue
        print(f"  Copy {sub} ...", flush=True)
        dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-r", f"{src}/.", str(dst)], check=False)
    return ok


def data_ready() -> bool:
    need = [REPO / p for p in DATA_READY_FILES]
    missing = [p.name for p in need if not p.exists()]
    if missing:
        print("  ✗ Thiếu:", missing)
        return False
    return True""",
)

CELL_CONFIG = code(
    """# ==================== CẤU HÌNH ====================
MODE = "auto"          # "auto" | "drive" | "kaggle"
VARIANT = "{VARIANT}"
EPOCHS = 30
BATCH_SIZE = {BATCH_DEFAULT}
LR = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 42
SAVE_TO_DRIVE = True
RESUME = False         # True -> tiếp tục từ checkpoint cuối trên Drive
DRIVE_DATA_DIR = "DAKHDL"      # thư mục Drive chứa data/processed + data/splits
DRIVE_OUT_DIR = "DAKHDL_runs"  # nơi lưu checkpoint + kết quả
# ===================================================

print("CẤU HÌNH:")
for k in ["MODE", "VARIANT", "EPOCHS", "BATCH_SIZE", "LR", "SEED"]:
    print(f"  {k} = {globals()[k]}")""",
)

CELL_CFG_WRITE = code(
    """# Ghi config riêng cho Colab (không sửa config gốc trong repo)
import yaml

def write_configs(branch: str, variant: str, batch_size: int):
    train_cfg = yaml.safe_load(
        (REPO / "configs/train_config.yaml").read_text(encoding="utf-8"))
    train_cfg["learning_rate"] = LR
    train_cfg["weight_decay"] = WEIGHT_DECAY
    train_cfg["epochs"] = EPOCHS
    train_cfg["seed"] = SEED
    train_cfg["checkpoint_dir"] = str(REPO / "models/checkpoints")
    train_cfg["mixed_precision"] = True
    (REPO / "configs/train_config_colab.yaml").write_text(
        yaml.safe_dump(train_cfg, allow_unicode=True), encoding="utf-8")

    model_cfg = yaml.safe_load(
        (REPO / "configs/model_config.yaml").read_text(encoding="utf-8"))
    model_cfg[branch]["variant"] = variant
    (REPO / "configs/model_config_colab.yaml").write_text(
        yaml.safe_dump(model_cfg, allow_unicode=True), encoding="utf-8")

    data_cfg = yaml.safe_load(
        (REPO / "configs/data_config.yaml").read_text(encoding="utf-8"))
    data_cfg[branch]["batch_size"] = batch_size
    data_cfg[branch]["num_workers"] = 2
    (REPO / "configs/data_config_colab.yaml").write_text(
        yaml.safe_dump(data_cfg, allow_unicode=True), encoding="utf-8")
    print(f"✅ Config đã ghi: variant={variant}, epochs={EPOCHS}, bs={batch_size}")""",
)

CELL_TRAIN = code(
    """# Chạy train (dùng chung trainer của repo)
import subprocess

train_cmd = [
    sys.executable, "-m", "src.training",
    "--branch", "{BRANCH}",
    "--variant", VARIANT,
    "--config", "configs/train_config_colab.yaml",
    "--data-config", "configs/data_config_colab.yaml",
    "--model-config", "configs/model_config_colab.yaml",
    "--train-csv", "{TRAIN_CSV}",
    "--val-csv", "{VAL_CSV}",
    "--epochs", str(EPOCHS),
    "--seed", str(SEED),
]
if RESUME:
    last = REPO / "models/checkpoints/{BRANCH}/last.pt"
    if last.exists():
        train_cmd += ["--resume", str(last)]
        print(f"▶ Resume từ {last}")
    else:
        print("⚠️ RESUME=True nhưng không có last.pt — train từ đầu")

print("$ " + " ".join(train_cmd))
result = subprocess.run(train_cmd, cwd=REPO)
if result.returncode != 0:
    raise SystemExit(f"❌ Train thất bại (code {result.returncode})")
print("✅ Train hoàn tất")""",
)

CELL_EVAL = code(
    """# Đánh giá val/test (metrics.json + confusion matrix + error analysis)
import subprocess

eval_cmd = [
    sys.executable, "-m", "src.evaluation",
    "--branch", "{BRANCH}",
    "--variant", VARIANT,
    "--ckpt", "models/checkpoints/{BRANCH}/best.pt",
    "--val-csv", "{VAL_CSV}",
    "--test-csv", "{TEST_CSV}",
    "--run-dir", "results/runs/eval_{BRANCH}",
    "--out", "results/metrics_{BRANCH}_{VARIANT}.json",
]
print("$ " + " ".join(eval_cmd))
result = subprocess.run(eval_cmd, cwd=REPO)
if result.returncode != 0:
    raise SystemExit(f"❌ Eval thất bại (code {result.returncode})")
print("✅ Eval hoàn tất")""",
)

CELL_REPORT = code(
    """# Sinh report.html offline 100% (1 file duy nhất, mở bằng double-click)
import subprocess

rp = REPO / "results/runs/eval_{BRANCH}/report.html"
if not (REPO / "results/runs/eval_{BRANCH}/metrics.json").exists():
    print("⚠️ Chưa có metrics.json — chạy ô đánh giá ở trước")
else:
    r = subprocess.run(
        [sys.executable, "-m", "src.evaluation.visualize_html",
         "--run-dir", "results/runs/eval_{BRANCH}",
         "--out", str(rp)],
        cwd=REPO, capture_output=True, text=True,
        encoding="utf-8", errors="replace")
    if rp.exists():
        print(f"✅ report.html: {rp.stat().st_size/1e6:.2f} MB")
        print(f"   → {rp}")
    else:
        print("⚠️ Không sinh được report.html:")
        print((r.stderr or r.stdout or "")[-600:])""",
)

CELL_SAVE_DRIVE = code(
    """# Lưu checkpoint + kết quả lên Drive (bảo vệ khi Colab bị ngắt session)
if SAVE_TO_DRIVE:
    dst = DRIVE_OUT / f"{BRANCH}_{VARIANT}"
    dst.mkdir(parents=True, exist_ok=True)

    src_ck = REPO / "models/checkpoints/{BRANCH}"
    if src_ck.exists():
        for f in src_ck.glob("*.pt"):
            shutil.copy2(f, dst / f.name)
        print(f"✅ Checkpoint → {dst}")
    else:
        print("⚠️ Chưa có checkpoint")

    runs = sorted((REPO / "results/runs").glob("*_{BRANCH}"))
    if runs:
        shutil.copytree(runs[-1], dst / runs[-1].name, dirs_exist_ok=True)
        print(f"✅ Run dir → {dst / runs[-1].name}")

    eval_dir = REPO / "results/runs/eval_{BRANCH}"
    if eval_dir.exists():
        shutil.copytree(eval_dir, dst / "eval", dirs_exist_ok=True)
        print(f"✅ Eval + report.html → {dst / 'eval'}")
else:
    print("⏭ SAVE_TO_DRIVE=False — bỏ qua")""",
)

CELL_EXPORT = code(
    """# Tải kết quả về máy
from google.colab import files

out = REPO / "results" / "export_{BRANCH}_{VARIANT}"
out.mkdir(parents=True, exist_ok=True)

# metrics.json
src_m = REPO / "results/metrics_{BRANCH}_{VARIANT}.json"
if src_m.exists():
    shutil.copy2(src_m, out / "metrics.json")
else:
    print("⚠️ Chưa có metrics.json")

# report.html
rp = REPO / "results/runs/eval_{BRANCH}/report.html"
if rp.exists():
    shutil.copy2(rp, out / "report.html")
else:
    print("⚠️ Chưa có report.html")

# anh
plots = REPO / "results/runs/eval_{BRANCH}/plots"
if plots.exists():
    for f in plots.glob("*.png"):
        shutil.copy2(f, out / f.name)

# checkpoint
ck = REPO / "models/checkpoints/{BRANCH}/best.pt"
if ck.exists():
    shutil.copy2(ck, out / "best.pt")
else:
    print("⚠️ Chưa có best.pt")

print("\\nFiles:", sorted(f.name for f in out.iterdir()))
print("\\n⬇️ Đang tải xuống:")
for f in sorted(out.iterdir()):
    files.download(str(f))""",
)

CELL_PLOTS = code(
    """# Vẽ thêm biểu đồ từ metrics.json (per-class F1, loss curve)
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(REPO))
from src.evaluation.visualize import plot_per_class_f1, plot_loss_curve

mp = REPO / "results/metrics_{BRANCH}_{VARIANT}.json"
if not mp.exists():
    print("⚠️ Chưa có metrics.json — chạy ô đánh giá trước")
else:
    M = json.loads(mp.read_text(encoding="utf-8"))
    for split, blk in M.get("splits", {{}}).items():
        pc = blk.get("per_class", [])
        if pc:
            p = plot_per_class_f1(
                pc, REPO / f"results/f1_{BRANCH}_{{split}}.png",
                title=f"F1 / Precision / Recall theo lớp — {{split.upper()}}")
            print("  →", p)

    # loss curve tu trainer metrics.json
    runs = sorted((REPO / "results/runs").glob("*_{BRANCH}"))
    for rd in runs:
        tm = rd / "metrics.json"
        if tm.exists():
            hist = json.loads(tm.read_text(encoding="utf-8")).get("history", [])
            if hist:
                p = plot_loss_curve(hist, REPO / f"results/loss_{BRANCH}.png",
                                    title=f"Training curve — {{VARIANT}}")
                print("  →", p)
            break""",
)

# ---------------------------------------------------------------- face

FACE_CELLS = [
    md("# Train nhánh MẶT — Emotion Fusion (ResNet-50 / EfficientNet / ViT)",
       "",
       "Notebook train nhánh khuôn mặt trên Google Colab.",
       "",
       "**Quy trình:** cài thư viện → lấy dữ liệu → kiểm tra split → train → "
       "đánh giá val/test → sinh report.html → tải kết quả.",
       "",
       "> ⚠️ Sửa ô **CẤU HÌNH** (ô 3) trước khi chạy. Sau đó "
       "**Runtime → Run all**.",
       "",
       "> 💡 **Cách nhanh nhất:** zip `data/processed/` + `data/splits/` (giữ "
       "nguyên cấu trúc thư mục), upload lên Drive tại `DAKHDL/`, rồi đặt "
       "`MODE=\"drive\"`."),
    md("## Ô 0 — Chuẩn bị môi trường"),
    CELL_SETUP,
    md("## Ô 1 — Clone repo + mount Drive"),
    CELL_CLONE,
    CELL_DRIVE,
    CELL_COPY,
    md("## Ô 2 — Cài thư viện"),
    CELL_PIP,
    md("## Ô 3 — Kiểm tra GPU"),
    CELL_GPU,
    md("## Ô 4 — CẤU HÌNH (sửa ở đây)"),
    CELL_CONFIG,
    md("## Ô 5 — Chuẩn bị dữ liệu",
       "",
       "| MODE | Cách hoạt động |",
       "|---|---|",
       "| `drive` | Đọc `data/processed/` + `data/splits/` từ Drive (bạn đã zip sẵn) |",
       "| `kaggle` | Tải FER2013 + ảnh extra từ Kaggle, rồi build lại từ đầu |",
       "| `auto` | Thử Drive trước, không có thì chuyển sang Kaggle |"),
    code(
        """if MODE in ("auto", "drive"):
    print("→ Thử lấy từ Drive...")
    copy_from_drive()

if MODE == "kaggle" or (MODE == "auto" and not data_ready()):
    if MODE == "auto":
        print("→ Drive không có dữ liệu, chuyển sang tải từ Kaggle")
    print("\\n=== Tải & build dữ liệu từ đầu (~40-60 phút) ===")

    # Dán nội dung kaggle.json vào đây (dạng JSON object, 1 dòng)
    KAGGLE_JSON = \"\"\"  # ← DÁN kaggle.json VÀO ĐÂY
    {}
    \"\"\"
    if KAGGLE_JSON.strip():
        p = Path("/root/.kaggle/kaggle.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(KAGGLE_JSON, encoding="utf-8")
        os.chmod(p, 0o600)
        print("✅ Đã cấu hình kaggle.json")
    else:
        print("⚠️ Chưa có Kaggle key — nếu tải lỗi, hãy dùng MODE='drive'")

    for cmd in [
        "python -m src.data.download_fer",
        "python -m src.data.download_face_extra",
        "python -m src.data.build_face_10k",
        "python -m src.data.make_hq_splits",
    ]:
        print(f"\\n$ {cmd}")
        r = subprocess.run([sys.executable, "-m"] + cmd.split()[2:], cwd=REPO)
        if r.returncode != 0:
            print(f"⚠️ {cmd} lỗi (code {r.returncode})")

print("\\nDữ liệu sẵn sàng:", data_ready())
if not data_ready():
    raise SystemExit("❌ Không có dữ liệu — kiểm tra MODE hoặc zip lại Drive")""",
    ),
    md("## Ô 6 — Kiểm tra split",
       "",
       "Xác nhận train = 7.000/lớp, val/test cân bằng, file tồn tại thật."),
    code(
        """import pandas as pd
from collections import Counter

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

for split in ("train", "val", "test"):
    p = REPO / f"data/splits/face_hq_{split}.csv"
    df = pd.read_csv(p)
    cnt = Counter(df["label"].astype(int).tolist())
    vals = [cnt.get(i, 0) for i in range(10)]
    print(f"\\n{split}: n={len(df)}  min/max={min(vals)}/{max(vals)}")
    for i, lb in enumerate(LABELS):
        print(f"   {lb:<10} {cnt.get(i, 0):>6}")

df = pd.read_csv(REPO / "data/splits/face_hq_train.csv")
miss = sum(1 for f in df["filepath"] if not (REPO / f).exists())
print(f"\\nFile train không tồn tại: {miss} / {len(df)}")
if miss:
    print("❌ Thiếu file — chạy lại ô chuẩn bị dữ liệu")""",
    ),
    md("## Ô 7 — Train"),
    CELL_CFG_WRITE,
    CELL_TRAIN,
    md("## Ô 8 — Đánh giá val/test"),
    CELL_EVAL,
    md("## Ô 9 — Sinh report.html (offline 100%)"),
    CELL_REPORT,
    md("## Ô 10 — Biểu đồ bổ sung"),
    CELL_PLOTS,
    md("## Ô 11 — Lưu lên Drive + tải về máy"),
    CELL_SAVE_DRIVE,
    CELL_EXPORT,
    md("## Ô 12 — Test nhanh trên ảnh của bạn"),
    code(
        """from google.colab import files as colab_files
from PIL import Image

uploaded = colab_files.upload()
if uploaded:
    name = list(uploaded.keys())[0]
    path = Path(name)
    path.write_bytes(uploaded[name])
else:
    # Không upload -> dung 1 anh mau co san trong repo de kiem tra pipeline
    demo = REPO / "data/processed/demo"
    cands = sorted(demo.glob("*.png")) if demo.exists() else []
    if not cands:
        print("⚠️ Không có ảnh để test — bỏ qua ô này")
        cands = []
    path = cands[0] if cands else None
    print(f"Dùng ảnh mẫu: {path}")

if path is not None:
    from src.models.architecture import build_model
    from src.data.transforms import build_val_face_transform

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("face", variant=VARIANT, num_classes=10,
                        pretrained=False).to(dev).eval()
    state = torch.load(REPO / "models/checkpoints/face/best.pt",
                       map_location=dev, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)

    tf = build_val_face_transform()
    x = tf(Image.open(path).convert("L")).unsqueeze(0).to(dev)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=-1)[0].cpu().numpy()
    top = int(probs.argmax())
    print(f"\\nDự đoán: {LABELS[top]}  (confidence {probs[top]:.3f})")
    for i, lb in enumerate(LABELS):
        print(f"   {lb:<10} {probs[i]:.4f}")""",
    ),
]

# ---------------------------------------------------------------- audio

AUDIO_CELLS = [
    md("# Train nhánh TIẾNG — Emotion Fusion (CNN+Mel / BiLSTM / Wav2Vec2)",
       "",
       "Notebook train nhánh giọng nói trên Google Colab.",
       "",
       "**Quy trình:** cài thư viện → lấy dữ liệu → kiểm tra split + leakage "
       "speaker → train → đánh giá val/test → sinh report.html → tải kết quả.",
       "",
       "> ⚠️ Sửa ô **CẤU HÌNH** (ô 3) trước khi chạy. Sau đó "
       "**Runtime → Run all**.",
       "",
       "> 💡 **Khuyến nghị `MODE=\"drive\"`:** bộ WAV đã build sẵn. Pipeline "
       "tải lại cần RAVDESS (tải thủ công từ Zenodo) + CREMA-D + ASVP-ESD + "
       "MEAD — lâu và dễ lỗi hơn nhiều."),
    md("## Ô 0 — Chuẩn bị môi trường"),
    CELL_SETUP,
    md("## Ô 1 — Clone repo + mount Drive"),
    CELL_CLONE,
    CELL_DRIVE,
    CELL_COPY,
    md("## Ô 2 — Cài thư viện"),
    CELL_PIP,
    md("## Ô 3 — Kiểm tra GPU"),
    CELL_GPU,
    md("## Ô 4 — CẤU HÌNH (sửa ở đây)"),
    CELL_CONFIG,
    md("## Ô 5 — Chuẩn bị dữ liệu"),
    code(
        """if MODE in ("auto", "drive"):
    print("→ Thử lấy từ Drive...")
    copy_from_drive()

if MODE == "kaggle" or (MODE == "auto" and not data_ready()):
    if MODE == "auto":
        print("→ Drive không có dữ liệu, chuyển sang tải từ nguồn")
    print("\\n=== Tải & build dữ liệu (~60-90 phút) ===")

    KAGGLE_JSON = \"\"\"  # ← DÁN kaggle.json VÀO ĐÂY
    {}
    \"\"\"
    if KAGGLE_JSON.strip():
        p = Path("/root/.kaggle/kaggle.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(KAGGLE_JSON, encoding="utf-8")
        os.chmod(p, 0o600)
        print("✅ Đã cấu hình kaggle.json")
    else:
        print("⚠️ Chưa có Kaggle key — nếu tải lỗi, hãy dùng MODE='drive'")

    for cmd in [
        "python -m src.data.download_asvp",
        "python -m src.data.download_cremad",
        "python -m src.data.make_splits",
        "python -m src.data.build_audio_wav_10k",
    ]:
        print(f"\\n$ {cmd}")
        r = subprocess.run([sys.executable, "-m"] + cmd.split()[2:], cwd=REPO)
        if r.returncode != 0:
            print(f"⚠️ {cmd} lỗi (code {r.returncode})")

print("\\nDữ liệu sẵn sàng:", data_ready())
if not data_ready():
    raise SystemExit("❌ Không có dữ liệu — hãy dùng MODE='drive'")""",
    ),
    md("## Ô 6 — Kiểm tra split + leakage speaker",
       "",
       "Quan trọng với nhánh tiếng: **speaker phải không rò giữa các split** "
       "(train ∩ val = train ∩ test = val ∩ test = 0). Nếu rò, số liệu đánh "
       "giá sẽ ảo."),
    code(
        """import pandas as pd
from collections import Counter

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

dfs = {}
for split in ("train", "val", "test"):
    dfs[split] = pd.read_csv(
        REPO / f"data/splits/audio_wav_hq_{split}.csv")
    cnt = Counter(dfs[split]["label"].astype(int).tolist())
    vals = [cnt.get(i, 0) for i in range(10)]
    print(f"\\n{split}: n={len(dfs[split])}  min/max={min(vals)}/{max(vals)}")
    for i, lb in enumerate(LABELS):
        print(f"   {lb:<10} {cnt.get(i, 0):>6}")

print("\\n" + "=" * 60)
print("LEAKAGE SPEAKER (phải bằng 0)")
print("=" * 60)
spk = {sp: set(df["speaker"].astype(str)) for sp, df in dfs.items()}
leak = False
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    inter = spk[a] & spk[b]
    ok = not inter
    leak |= bool(inter)
    print(f"  {a} ∩ {b} = {len(inter):>4}  {'✅ OK' if ok else '❌ RÒ'}")
    if inter:
        print(f"     ví dụ: {list(inter)[:5]}")
if leak:
    print("⚠️ CÓ LEAKAGE — số liệu đánh giá sẽ ảo, cần rebuild split")

miss = sum(1 for f in dfs["train"]["filepath"] if not (REPO / f).exists())
print(f"\\nFile train không tồn tại: {miss} / {len(dfs['train'])}")""",
    ),
    md("## Ô 7 — Train"),
    CELL_CFG_WRITE,
    CELL_TRAIN,
    md("## Ô 8 — Đánh giá val/test"),
    CELL_EVAL,
    md("## Ô 9 — Sinh report.html (offline 100%)"),
    CELL_REPORT,
    md("## Ô 10 — Biểu đồ bổ sung"),
    CELL_PLOTS,
    md("## Ô 11 — Lưu lên Drive + tải về máy"),
    CELL_SAVE_DRIVE,
    CELL_EXPORT,
    md("## Ô 12 — Test nhanh trên file WAV của bạn"),
    code(
        """from google.colab import files as colab_files

uploaded = colab_files.upload()
if uploaded:
    name = list(uploaded.keys())[0]
    path = Path(name)
    path.write_bytes(uploaded[name])
else:
    # Không upload -> dung 1 file WAV mau co san de kiem tra pipeline
    demo = REPO / "data/processed/demo"
    cands = sorted(demo.glob("*.wav")) if demo.exists() else []
    path = cands[0] if cands else None
    print(f"Dùng file mẫu: {path}")

if path is not None:
    import librosa
    from src.models.architecture import (build_model,
                                         RAW_WAVEFORM_VARIANTS)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("audio", variant=VARIANT, num_classes=10,
                        pretrained=False,
                        wav2vec2_cfg={"model_name": "facebook/wav2vec2-base"}
                        ).to(dev).eval()
    state = torch.load(REPO / "models/checkpoints/audio/best.pt",
                       map_location=dev, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)

    raw = VARIANT in RAW_WAVEFORM_VARIANTS
    y, _ = librosa.load(str(path), sr=16000, mono=True,
                         duration=1.0 if raw else 4.0)
    y = y - y.mean()
    y = y / (y.std() + 1e-6)
    if raw:
        x = torch.from_numpy(y.astype("float32"))[None, None, :].to(dev)
    else:
        mel = librosa.feature.melspectrogram(y=y, sr=16000, n_mels=128)
        mel = librosa.power_to_db(mel, ref=np.max).astype("float32")
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        x = torch.from_numpy(mel)[None, None, :, :].to(dev)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=-1)[0].cpu().numpy()
    top = int(probs.argmax())
    print(f"\\nDự đoán: {LABELS[top]}  (confidence {probs[top]:.3f})")
    for i, lb in enumerate(LABELS):
        print(f"   {lb:<10} {probs[i]:.4f}")""",
    ),
]


# ---------------------------------------------------------------- build

def fill(tpl: str, branch: str, variant: str, batch: int,
         train_csv: str, val_csv: str, test_csv: str,
         ready_files: list[str]) -> list[dict]:
    """Thay placeholder trong cac cell dung chung."""
    out = []
    for c in tpl:
        src = c.get("source", [])
        src = "".join(src) if isinstance(src, list) else src
        src = (src.replace("{BRANCH}", branch)
                  .replace("{VARIANT}", variant)
                  .replace("{BATCH_DEFAULT}", str(batch))
                  .replace("{TRAIN_CSV}", train_csv)
                  .replace("{VAL_CSV}", val_csv)
                  .replace("{TEST_CSV}", test_csv))
        c2 = dict(c)
        c2["source"] = src.splitlines(keepends=True)
        out.append(c2)

    # them DATA_READY_FILES vao cell setup
    for c in out:
        src = "".join(c.get("source", []))
        if "def data_ready" in src:
            c["source"] = src.replace(
                "DATA_READY_FILES",
                json.dumps(ready_files)
            ).splitlines(keepends=True)
    return inject_pathfix(out)


def inject_pathfix(cells: list[dict]) -> list[dict]:
    """Chen khoi chong loi 'No module named src' vao dau cell co `from src.`.

    Cell nao da co `_cands` thi bo qua (idempotent).
    """
    fix_src = "".join(CELL_PATHFIX["source"]).rstrip("\n")
    fix_lines = fix_src.split("\n")

    out = []
    for c in cells:
        if c.get("cell_type") == "code":
            src = "".join(c.get("source", []))
            if ("from src." in src or "import src." in src) and "_cands" not in src:
                lines = src.split("\n")
                ins_at = None
                for li, ln in enumerate(lines):
                    s = ln.strip()
                    if s.startswith("import ") or s.startswith("from "):
                        ins_at = li
                        break
                if ins_at is not None:
                    new_text = "\n".join(lines[:ins_at] + fix_lines + lines[ins_at:])
                    c = dict(c)
                    c["source"] = new_text.splitlines(keepends=True)
        out.append(c)
    return out


def main():
    print("Sinh notebook Colab:")

    face = fill(FACE_CELLS, "face", "resnet50_gray", 64,
                "data/splits/face_hq_train.csv",
                "data/splits/face_hq_val.csv",
                "data/splits/face_hq_test.csv",
                ["data/processed/face_10k",
                 "data/splits/face_hq_train.csv",
                 "data/splits/face_hq_val.csv",
                 "data/splits/face_hq_test.csv"])
    save("train_face_colab.ipynb", face)

    audio = fill(AUDIO_CELLS, "audio", "cnn_mel_4blocks", 32,
                 "data/splits/audio_wav_hq_train.csv",
                 "data/splits/audio_wav_hq_val.csv",
                 "data/splits/audio_wav_hq_test.csv",
                 ["data/processed/audio_wav_10k",
                  "data/splits/audio_wav_hq_train.csv",
                  "data/splits/audio_wav_hq_val.csv",
                  "data/splits/audio_wav_hq_test.csv"])
    save("train_audio_colab.ipynb", audio)


if __name__ == "__main__":
    main()
