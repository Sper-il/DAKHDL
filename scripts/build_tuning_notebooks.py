"""Sinh 2 notebook Colab: TUNING + BASELINE + TRAIN FINAL (mặt / tiếng).

Quy trình trong mỗi notebook:
  1. Cài thư viện + check GPU
  2. Clone repo
  3. Tải data.7z từ Google Drive (gdown) → giải nén 7z
  4. Kiểm tra split (+ leakage speaker cho audio)
  5. BASELINE: train 40 epoch, patience 10
  6. TUNING: random search N trial × 20 epoch (5 HP × 5 giá trị)
  7. Báo cáo tuning: biểu đồ + HTML
  8. So sánh model variant → chọn model tốt nhất
  9. TRAIN FINAL: 40 epoch, patience 10 với cấu hình thắng
 10. Đánh giá val/test + report.html
 11. Lưu Drive + tải về máy

Chạy: python scripts/build_tuning_notebooks.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks"

# ID file data.7z trên Google Drive (nguồn dữ liệu chính)
DRIVE_FILE_ID = "1KjE-KHDtUyUiZhSKDv-ULnTWt72LVxCo"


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


# ---------------------------------------------------------------- cells

CELL_SETUP = code(
    """import os, sys, shutil, subprocess, time, json, math, re
from pathlib import Path

REPO = Path("/content/DAKHDL")
os.environ["PYTHONPATH"] = str(REPO)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
print("sys.path OK:", REPO)""",
)

CELL_PIP = code(
    """# Cài đặt thư viện (chạy 1 lần đầu, ~3-5 phút)
!pip install -q --upgrade pip
!pip install -q torch torchvision torchaudio transformers albumentations opencv-python librosa soundfile scikit-learn matplotlib pandas pyyaml tensorboard gdown p7zip""",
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
    torch.cuda.empty_cache()
else:
    print("⚠️ KHÔNG CÓ GPU — train sẽ chậm ~50 lần.")
    print("   Bật GPU: Runtime → Change runtime type → T4 GPU")""",
)

CELL_PERF = code(
    """# ============ TỐI ƯU CÔNG SUẤT CHO COLAB T4 ============
# T4 (Turing, 16 GB, 2 vCPU) bị giới hạn bởi bandwidth bộ nhớ + CUDA core.
# Module src/training/colab_perf.py bật:
#   - TF32 matmul              : +15-25% ở FC/attention
#   - cudnn.benchmark           : +5-15%  (chọn thuật toán conv tối ưu)
#   - AMP FP16 (tensor core)   : +1.5-2 lần
#   - channels_last (NHWC)     : +10-30% ở CNN (tensor core chỉ chạy NHWC)
#   - persistent_workers        : tiết kiệm ~2-5 s/epoch
#   - prefetch_factor=4        : GPU ít khi đứng chờ
#   - pin_memory + non_blocking : chuyển CPU->GPU không chờ
from src.training.colab_perf import (setup_colab_perf, tune_batch_size,
                                     optimal_num_workers, report_perf)

PERF = setup_colab_perf(enable_compile=True)

# --- batch size tu chon theo VRAM thuc te ---
# Neu nguoi dung da sua BATCH_SIZE trong o CAU HINHH thi giu nguyen.
if "BATCH_SIZE" not in globals() or not BATCH_SIZE:
    BATCH_SIZE = tune_batch_size(BRANCH)
if "NUM_WORKERS" not in globals() or not NUM_WORKERS:
    NUM_WORKERS = optimal_num_workers()

print(report_perf(num_workers=NUM_WORKERS))
print(f"\\n=> BATCH_SIZE = {{BATCH_SIZE}}")
print(f"=> NUM_WORKERS = {{NUM_WORKERS}}")
print("=> Moi lenh train phia sau deu tu bat --optimize-perf")""",
)

CELL_CLONE = code(
    """# Clone repo (hoặc pull nếu đã có)
if (REPO / "src").exists():
    print("Repo đã tồn tại — pull bản mới...")
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=False)
else:
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/Sper-il/DAKHDL.git",
         str(REPO)], capture_output=True, text=True)
    print(r.stdout, r.stderr)

assert (REPO / "src").exists(), "❌ Clone repo thất bại — kiểm tra mạng"
assert (REPO / "src/training/tuner.py").exists(), \\
    "❌ Repo chưa có tuner.py — hãy pull bản mới nhất"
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

CELL_CONFIG = code(
    """# ==================== CẤU HÌNH ====================
BRANCH = "{BRANCH}"             # face | audio
TUNING_VARIANT = "{VARIANT}"    # variant dùng cho tuning
BATCH_SIZE = {BATCH_DEFAULT}

# --- Tuning ---
SEARCH = "grid"            # grid = thu HET to hop (4^4 = 256, deterministic)
N_TRIALS = 0               # 0 = khong gioi han (grid: thu het 256 to hop)
TRIAL_EPOCHS = 15           # epoch moi trial (yeu cau deu tai)
TRIAL_PATIENCE = 10

# --- So sanh variant (chon model tot nhat) ---
COMPARE_VARIANTS = True
VARIANT_EPOCHS = 5            # epoch ngan cho moi variant

# --- Train cuoi ---
FINAL_EPOCHS = 60             # yeu cau deu tai
FINAL_PATIENCE = 15           # dung neu 15 epoch khong cai thien

SEED = 42
NUM_WORKERS = 2
SAVE_TO_DRIVE = True
DRIVE_FILE_ID = "{DRIVE_FILE_ID}"   # data.7z trên Google Drive
DRIVE_OUT_DIR = "DAKHDL_runs"
# ===================================================

print("CẤU HÌNH:")
for k in ["BRANCH", "TUNING_VARIANT", "SEARCH", "N_TRIALS", "TRIAL_EPOCHS",
          "FINAL_EPOCHS", "FINAL_PATIENCE", "BATCH_SIZE", "SEED"]:
    print(f"  {k} = {globals()[k]}")""",
)

CELL_DOWNLOAD = code(
    """# ============ Tải data.7z + giải nén ============
# 3 nguồn, theo thứ tự ưu tiên:
#   1. Đã có sẵn trên máy (bạn tự upload): /content/data.7z, /content/data_archive/data.7z,
#      /content/DAKHDL/data.7z, hoặc biến môi trường DATA_7Z
#   2. Google Drive (gdown) — file ID trong ô CẤU HÌNH
#   3. Kaggle (nếu có file trong dataset)
#
# Yêu cầu: sau khi giải nén phải có data/splits/ + data/processed/
import urllib.request

ARCHIVE_DIR = Path("/content/data_archive")
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE = ARCHIVE_DIR / "data.7z"

# Cac noi dung co the chua data.7z (ban tu upload)
def _local_candidates() -> list[str]:
    \"\"\"Danh sach duong dan co the chua data.7z.

    Doc ``os.environ["DATA_7Z"]`` tai luc goi (khong phai luc import) de
    bien moi truong set sau khi cell chay van duoc nhan dien.
    \"\"\"
    cands = [os.environ.get("DATA_7Z", "")]
    cands += [
        "/content/data.7z",
        "/content/data_archive/data.7z",
        "/content/DAKHDL/data.7z",
        "/content/dataset/data.7z",
    ]
    return [c for c in cands if c]

def _find_local_archive() -> Path | None:
    \"\"\"Tim data.7z da co san tren may.\"\"\"
    for c in _local_candidates():
        p = Path(c)
        if p.exists() and p.stat().st_size > 1_000_000:
            return p
    return None

def _download_from_drive(file_id: str, out: Path) -> bool:
    \"\"\"Tai file lon tu Google Drive, xu ly 'Virus scan warning'.

    File >100 MB tren Drive tra ve trang HTML chu khi co confirm token.
    gdown xu ly duoc; urllib thi can tu lay token.
    \"\"\"
    print("→ Thu tai bang gdown...")
    try:
        import gdown
        gdown.download(id=file_id, output=str(out), quiet=False, resume=True)
        if out.exists() and out.stat().st_size > 1_000_000:
            return True
    except Exception as exc:
        print(f"⚠️ gdown lỗi: {exc}")

    # Fallback: tu lay confirm token tu trang warning
    print("→ Thu tai truc tiep (uc?export=download)...")
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        # Trang warning chua token -> trang HTML ~2 KB, khong phai file 7z
        if len(data) > 1_000_000:
            out.write_bytes(data)
            return True
        html = data.decode("utf-8", errors="ignore")
        token = ""
        for pat in (r'name="confirm"\\s+value="([^"]+)"',
                    r'confirm=([0-9A-Za-z_-]+)&'):
            m = re.search(pat, html)
            if m:
                token = m.group(1)
                break
        if not token:
            print("❌ Drive tra ve trang HTML (khong phai file 7z) va khong lay duoc confirm token")
            return False
        real = (f"https://drive.usercontent.google.com/download?id={file_id}"
                f"&export=download&confirm=t&confirm={token}")
        print(f"→ Có confirm token, tải lại...")
        urllib.request.urlretrieve(real, str(out))
        return out.exists() and out.stat().st_size > 1_000_000
    except Exception as exc:
        print(f"❌ Tải thất bại: {exc}")
        return False


def download_archive() -> bool:
    \"\"\"Đảm bảo có data.7z ở ARCHIVE. Ưu tiên file có sẵn trên máy.\"\"\"
    local = _find_local_archive()
    if local is not None:
        if local != ARCHIVE:
            print(f"→ Dùng data.7z có sẵn: {local}")
            if ARCHIVE.exists() and ARCHIVE.stat().st_size > 1_000_000:
                return True
            ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, ARCHIVE)
        print(f"✅ data.7z có sẵn ({ARCHIVE.stat().st_size/1e9:.2f} GB) — bỏ qua tải")
        return True

    print("→ Không thấy data.7z trên máy — tải từ Google Drive")
    if not _download_from_drive(DRIVE_FILE_ID, ARCHIVE):
        return False

    size = ARCHIVE.stat().st_size
    print(f"✅ Đã tải data.7z: {size/1e9:.2f} GB")
    if size < 1_000_000:
        print("❌ File quá nhỏ — có thể là trang login, không phải file 7z")
        return False
    return True


def extract_archive() -> bool:
    \"\"\"Giải nén data.7z, tìm thư mục chứa data/splits + data/processed.\"\"\"
    for dest in (REPO, Path("/content")):
        if (dest / "data" / "splits").is_dir():
            print(f"✅ data/splits đã có trong {dest} — bỏ qua giải nén")
            return True

    print("→ Giải nén data.7z (có thể mất 10-20 phút)...")
    r = subprocess.run(
        ["7z", "x", str(ARCHIVE), "-o/content", "-y", "-bso0", "-bsp0"],
        capture_output=True, text=True)
    if r.returncode != 0:
        print("❌ 7z thất bại:", (r.stderr or r.stdout or "")[-800:])
        return False
    print("✅ Giải nén xong")
    return True


def find_data_root() -> Path | None:
    \"\"\"Tìm thư mục gốc chứa data/splits + data/processed.\"\"\"
    for base in (REPO, Path("/content")):
        if (base / "data" / "splits").is_dir():
            return base
    # tìm đệ quy 2 cấp
    for base in Path("/content").glob("*"):
        if base.is_dir() and (base / "data" / "splits").is_dir():
            return base
    for base in Path("/content").glob("*/*"):
        if base.is_dir() and (base / "data" / "splits").is_dir():
            return base
    return None


if download_archive():
    if extract_archive():
        root = find_data_root()
        print(f"📁 Data root: {root}")
        if root is None:
            raise SystemExit(
                "❌ Giải nén xong nhưng không thấy data/splits/.\\n"
                "   Kiểm tra data.7z có đúng cấu trúc: data/splits/ + data/processed/\\n"
                "   (xem lệnh 7z l data.7z để xem danh sách file bên trong)")
        if root != REPO:
            # repo đã clone ở /content/DAKHDL -> symlink data sang data thật
            tgt = REPO / "data"
            if tgt.exists() and not tgt.is_symlink():
                shutil.rmtree(tgt, ignore_errors=True)
            tgt.symlink_to(root / "data", target_is_directory=True)
            print(f"🔗 {tgt} -> {root / 'data'}")
    else:
        raise SystemExit(
            "❌ Giải nén data.7z thất bại.\\n"
            "   Nếu tự upload: đặt file ở /content/data.7z rồi chạy lại ô này")
else:
    raise SystemExit(
        "❌ Không có data.7z.\\n"
        "   Cách 1 (nhanh nhất): tự upload data.7z lên /content/data.7z rồi chạy lại ô này\\n"
        "   Cách 2: cho phép Colab truy cập Drive (Runtime → Connect Google Drive)\\n"
        f"   Cách 3: kiểm tra link Drive ID={DRIVE_FILE_ID} còn quyền chia sẻ")""",
)

CELL_CHECK = code(
    """# ============ Kiểm tra dữ liệu ============
import pandas as pd
from collections import Counter

LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise",
          "neutral", "contempt", "boredom", "excited"]

TRAIN_CSV = "{TRAIN_CSV}"
VAL_CSV = "{VAL_CSV}"
TEST_CSV = "{TEST_CSV}"

for path in (TRAIN_CSV, VAL_CSV, TEST_CSV):
    print(f"{'✅' if (REPO / path).exists() else '❌'} {path}")

dfs = {{}}
_missing = []
for name, path in (("train", TRAIN_CSV), ("val", VAL_CSV), ("test", TEST_CSV)):
    p = REPO / path
    if not p.exists():
        _missing.append(path)
        continue
    dfs[name] = pd.read_csv(p)

if _missing:
    _splits_dir = REPO / "data" / "splits"
    _have = sorted(q.name for q in _splits_dir.glob("*.csv")) if _splits_dir.is_dir() else []
    _nl = chr(10)
    _lines = ["\u274c Thi\u1ebfu " + str(len(_missing)) + " file split:"]
    _lines += ["   - " + m for m in _missing]
    _lines += [
        "",
        "   Nguy\u00ean nh\u00e2n: data.7z ch\u01b0a \u0111\u01b0\u1ee3c gi\u1ea3i n\u00e9n, ho\u1eb7c archive kh\u00f4ng ch\u1ee9a b\u1ed9 HQ.",
        "   C\u00e1ch kh\u1eafc ph\u1ee5c:",
        "   1. Upload data.7z l\u00ean /content/data.7z r\u1ed3i ch\u1ea1y l\u1ea1i \u00f4 'T\u1ea3i data.7z'",
        "   2. Ki\u1ec3m tra c\u1ea5u tr\u00fac archive: 7z l /content/data.7z",
        "      (ph\u1ea3i c\u00f3 data/splits/*.csv + data/processed/)",
        "   File split hi\u1ec7n c\u00f3 trong data/splits/: "
        + (", ".join(_have[:12]) if _have else "(th\u01b0 m\u1ee5c r\u1ed7ng)"),
    ]
    raise SystemExit(_nl.join(_lines))

# --- Thống kê phân bố lớp (nằm SAU khối kiểm tra thiếu file để luôn chạy) ---
for _name, _df in dfs.items():
    _cnt = Counter(_df["label"].astype(int).tolist())
    _vals = [_cnt.get(i, 0) for i in range(10)]
    print(f"\\n{{_name}}: n={{len(_df)}}  min/max={{min(_vals)}}/{{max(_vals)}}")
    for _i, _lb in enumerate(LABELS):
        print(f"   {{_lb:<10}} {{_cnt.get(_i, 0):>6}}")
{LEAKAGE_BLOCK}
print("\\n✅ Dữ liệu sẵn sàng")""",
)

CELL_MEL_CACHE = code(
    """# ============ [TIẾNG] Cache mel-spectrogram .npy ============
# Mỗi epoch đọc WAV + tính lại mel tốn ~70 ms/mẫu (12 giờ cho 70k mẫu).
# Tính mel 1 lần rồi lưu .npy -> đọc ~1 ms/mẫu (nhanh gấp ~60 lần).
# Trên Colab: ~20-30 phút, đổi lại tiết kiệm hàng giờ mỗi epoch.
import time
import pandas as pd

CACHE_ROOT = REPO / "data/processed/audio_mel_cache"
MEL_MANIFESTS = {{
    "train": "{TRAIN_CSV}",
    "val": "{VAL_CSV}",
    "test": "{TEST_CSV}",
}}

if BRANCH != "audio":
    print("⏭️ Nhánh mặt — không cần cache mel")
else:
    # Manifest _mel đã có sẵn -> chỉ trỏ sang, không tính lại (tiết kiệm ~30 phút
    # khi chạy lại notebook sau khi Colab ngắt session).
    # PHẢI kiểm tra file .npy thật sự tồn tại, không chỉ manifest — nếu cache bị
    # xoá giữa chừng thì manifest cũ vẫn còn nhưng dẫn tới file không tồn tại.
    _already = {{}}
    for _tag, _csv in MEL_MANIFESTS.items():
        _mel_csv = Path(_csv).with_name(
            Path(_csv).stem + "_mel" + Path(_csv).suffix)
        if not _mel_csv.exists():
            continue
        try:
            _df = pd.read_csv(_mel_csv)
            if "mel_path" not in _df.columns or len(_df) == 0:
                continue
            _np = [Path(p) for p in _df["mel_path"].tolist()]
            if not all(p.exists() for p in _np):
                _miss = sum(1 for p in _np if not p.exists())
                print(f"⚠️  Cache mel {{_tag}}: thiếu {{_miss}}/{{len(_np)}} file .npy"
                      " → sẽ tính lại")
                continue
        except Exception as _exc:
            print(f"⚠️  Đọc manifest mel {{_tag}} lỗi: {{_exc}} → sẽ tính lại")
            continue
        _already[_tag] = str(_mel_csv)
    if len(_already) == len(MEL_MANIFESTS):
        print("✅ Manifest mel đã có sẵn — bỏ qua bước tính cache")
        MEL_MANIFESTS = _already
        for _tag, _p in MEL_MANIFESTS.items():
            print(f"   {{_tag}}: {{_p}}")
        _CACHE_DONE = True
    else:
        _CACHE_DONE = False

if BRANCH == "audio" and not globals().get("_CACHE_DONE", False):
    t0 = time.time()
    cmd = [sys.executable, "-u", "-m", "src.data.build_mel_cache",
           "--cache-root", str(CACHE_ROOT), "--workers", "4"]
    for tag, csv_path in MEL_MANIFESTS.items():
        cmd += [f"--{{tag}}-csv", csv_path]
    print("→ Lệnh:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO))
    print(f"⏱️  Cache mel xong sau {{(time.time()-t0)/60:.1f}} phút")

    # dùng manifest có cột mel_path từ đây trở đi
    for tag, csv_path in MEL_MANIFESTS.items():
        mel_csv = Path(csv_path).with_name(
            Path(csv_path).stem + "_mel" + Path(csv_path).suffix)
        if mel_csv.exists():
            MEL_MANIFESTS[tag] = str(mel_csv)
            print(f"  {{tag}}: {{mel_csv}}")

if BRANCH == "audio":
    TRAIN_CSV = MEL_MANIFESTS["train"]
    VAL_CSV = MEL_MANIFESTS["val"]
    TEST_CSV = MEL_MANIFESTS["test"]
    print("✅ Sẽ train với manifest có cache:")
    for tag, p in MEL_MANIFESTS.items():
        print(f"   {{tag}}: {{p}}")

    # --- KIỂM TRA cache sau khi build (D-24) ---
    # `build_mel_cache` có thể bị ngắt giữa chừng -> manifest `_mel.csv` vẫn
    # được ghi nhưng file `.npy` chưa tạo xong. Trước đây điều này làm
    # `np.load` ném FileNotFoundError -> hỏng cả run train.
    # Nay: đếm rõ số file thiếu + AudioDataset tự trích lại từ WAV gốc.
    print("\\n" + "=" * 60)
    print("KIỂM TRA CACHE MEL")
    print("=" * 60)
    _tong_thieu = 0
    for _tag, _csv in MEL_MANIFESTS.items():
        try:
            _df = pd.read_csv(_csv)
        except Exception as _exc:
            print(f"  {{_tag}}: KHÔNG ĐỌC ĐƯỢC manifest ({{_exc}})")
            continue
        if "mel_path" not in _df.columns:
            print(f"  {{_tag}}: manifest không có cột 'mel_path'")
            continue
        _np = [Path(p) for p in _df["mel_path"].tolist()]
        _miss = sum(1 for p in _np if not p.exists())
        _tong_thieu += _miss
        _ok = len(_np) - _miss
        if _miss:
            print(f"  ⚠️  {{_tag}}: thiếu {{_miss}}/{{len(_np)}} file .npy")
            print(f"      -> AudioDataset sẽ TỰ TRÍCH LẠI từ WAV gốc")
            print(f"         (train vẫn chạy được, chỉ chậm hơn ~60 lần ở phần data)")
            print(f"      -> Muốn tạo lại cache đầy đủ: chạy lại ô này")
        else:
            print(f"  ✅ {{_tag}}: {{_ok}}/{{len(_np)}} file .npy — cache đầy đủ")
    if _tong_thieu:
        print("\\n⚠️  Cache chưa đầy đủ — nhưng KHÔNG chặn train.")
        print("   Ô 9 (baseline) sẽ chạy bình thường nhờ fallback trích mel "
              "từ WAV gốc.")""",
)

CELL_BASELINE = code(
    """# ============ BASELINE: train {FINAL_EPOCHS} epoch, patience {FINAL_PATIENCE} ============
# Cấu hình mặc định (LR 3e-4, WD 1e-4, dropout 0.3) -> mốc so sánh
import subprocess

baseline_dir = f"results/runs/baseline_{BRANCH}"
cmd = [
    sys.executable, "-m", "src.training.baseline",
    "--branch", BRANCH,
    "--mode", "baseline",
    "--train-csv", TRAIN_CSV,
    "--val-csv", VAL_CSV,
    "--epochs", str(FINAL_EPOCHS),
    "--patience", str(FINAL_PATIENCE),
    "--batch-size", str(BATCH_SIZE),
    "--num-workers", str(NUM_WORKERS),
    "--seed", str(SEED),
    "--optimize-perf",
    "--out-dir", baseline_dir,
]
print("$ " + " ".join(cmd))
t0 = time.time()
r = subprocess.run(cmd, cwd=REPO)
if r.returncode != 0:
    raise SystemExit(f"❌ Baseline thất bại (code {r.returncode})")
print(f"✅ Baseline xong trong {{(time.time()-t0)/60:.1f} phút")
print(f"   Run dir: {{baseline_dir}}")""",
)

CELL_TUNING = code(
    """# ============ TUNING: grid search 4 HP × 4 giá trị = 256 tổ hợp × {{TRIAL_EPOCHS}} epoch ============
# 4 siêu tham số × 4 giá trị = 4^4 = 256 tổ hợp, thử HẾT (không random).
# Chọn theo val_f1_macro (không dùng test).
#
# ⚠️ 256 trial × 15 epoch là khá lâu. Nếu Colab bị ngắt, **chạy lại ô này** —
#    những trial đã hoàn thành sẽ được bỏ qua (`--resume-trials`).
#    Muốn chạy thử nhanh: đổi SEARCH = "random" và N_TRIALS = 8.
import subprocess

tuning_dir = f"results/tuning/{BRANCH}"
cmd = [
    sys.executable, "-m", "src.training.tuner",
    "--branch", BRANCH,
    "--space", "configs/tuning_space.yaml",
    "--train-csv", TRAIN_CSV,
    "--val-csv", VAL_CSV,
    "--search", SEARCH,
    "--trials", str(N_TRIALS),
    "--epochs", str(TRIAL_EPOCHS),
    "--patience", str(TRIAL_PATIENCE),
    "--batch-size", str(BATCH_SIZE),
    "--num-workers", str(NUM_WORKERS),
    "--seed", str(SEED),
    "--variant", TUNING_VARIANT,
    "--out-dir", tuning_dir,
    "--resume-trials",       # bỏ qua trial đã chạy (an toàn khi bị ngắt)
    "--optimize-perf",       # TF32 + channels_last + persistent_workers
]
print("$ " + " ".join(cmd))
print(f"⚠️ Có thể mất nhiều giờ. Nếu bị ngắt, chạy lại ô này — "
      f"đã có trial sẽ được bỏ qua (resume).")
t0 = time.time()
r = subprocess.run(cmd, cwd=REPO)
if r.returncode != 0:
    raise SystemExit(f"❌ Tuning thất bại (code {r.returncode})")
print(f"✅ Tuning xong trong {{(time.time()-t0)/3600:.2f} giờ")

bc = tuning_dir + "/best_config.json"
if not (REPO / bc).exists():
    raise SystemExit("❌ Không có best_config.json")
print(json.dumps(json.loads((REPO / bc).read_text(encoding="utf-8")),
                 indent=2, ensure_ascii=False))""",
)

CELL_TUNING_REPORT = code(
    """# ============ Báo cáo tuning: biểu đồ + HTML ============
import subprocess

cmd = [
    sys.executable, "-m", "src.evaluation.tuning_report",
    "--branch", BRANCH,
    "--trials-csv", f"results/tuning/{BRANCH}/trials.csv",
    "--out-dir", f"results/tuning/{BRANCH}",
    "--baseline-dir", f"results/runs/baseline_{BRANCH}",
]
r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout[-2000:])
if r.returncode != 0:
    print("STDERR:", (r.stderr or "")[-2000:])

plots = sorted((REPO / f"results/tuning/{BRANCH}/plots").glob("*.png"))
print(f"\\n✅ {{len(plots)}} biểu đồ:")
for p in plots:
    print("   -", p.name)

html = REPO / f"results/tuning/{BRANCH}/tuning_report.html"
if html.exists():
    print(f"\\n✅ tuning_report.html: {{html.stat().st_size/1e6:.2f} MB")
    # hiển thị trực tiếp trong notebook
    try:
        from IPython.display import display, HTML
        display(HTML(html.read_text(encoding="utf-8")))
    except Exception:
        pass""",
)

CELL_VARIANTS = code(
    """# ============ So sánh model variant → chọn model tốt nhất ============
# Chạy mỗi variant {{VARIANT_EPOCHS}} epoch với cấu hình tốt nhất, so sánh val_f1_macro.
import subprocess

best_variant = TUNING_VARIANT
if COMPARE_VARIANTS:
    cmd = [
        sys.executable, "-m", "src.training.variant_search",
        "--branch", BRANCH,
        "--best-config", f"results/tuning/{BRANCH}/best_config.json",
        "--space", "configs/tuning_space.yaml",
        "--train-csv", TRAIN_CSV,
        "--val-csv", VAL_CSV,
        "--epochs", str(VARIANT_EPOCHS),
        "--patience", str(TRIAL_PATIENCE),
        "--batch-size", str(BATCH_SIZE),
        "--num-workers", str(NUM_WORKERS),
        "--seed", str(SEED),
        "--optimize-perf",
        "--out-dir", f"results/tuning/{BRANCH}/variants",
    ]
    print("$ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=REPO)
    if r.returncode != 0:
        print("⚠️ So sánh variant lỗi — dùng variant của tuning")
    else:
        bv = REPO / f"results/tuning/{BRANCH}/variants/best_variant.json"
        if bv.exists():
            best_variant = json.loads(bv.read_text(encoding="utf-8"))["best_variant"]
            print(f"\\n🏆 Model tốt nhất: {{best_variant}}")
            # copy bieu do so sanh
            import shutil
            vs = REPO / f"results/tuning/{BRANCH}/variants/variant_comparison.csv"
            if vs.exists():
                print(vs.read_text(encoding="utf-8"))

print(f"VARIANT DÙNG CHO FINAL: {{best_variant}}")""",
)

CELL_FINAL = code(
    """# ============ TRAIN FINAL: {{FINAL_EPOCHS}} epoch, patience {{FINAL_PATIENCE}} ============
# Dùng cấu hình tốt nhất (từ tuner) + model tốt nhất (từ so sánh variant).
import subprocess

final_dir = f"results/runs/final_{BRANCH}"
cmd = [
    sys.executable, "-m", "src.training.baseline",
    "--branch", BRANCH,
    "--mode", "final",
    "--best-config", f"results/tuning/{BRANCH}/best_config.json",
    "--variant", best_variant,
    "--train-csv", TRAIN_CSV,
    "--val-csv", VAL_CSV,
    "--epochs", str(FINAL_EPOCHS),
    "--patience", str(FINAL_PATIENCE),
    "--batch-size", str(BATCH_SIZE),
    "--num-workers", str(NUM_WORKERS),
    "--seed", str(SEED),
    "--optimize-perf",       # + torch.compile (final train chỉ chạy 1 lần)
    "--out-dir", final_dir,
]
print("$ " + " ".join(cmd))
t0 = time.time()
r = subprocess.run(cmd, cwd=REPO)
if r.returncode != 0:
    raise SystemExit(f"❌ Final train thất bại (code {r.returncode})")
print(f"✅ Final train xong trong {{(time.time()-t0)/60:.1f} phút")

mj = REPO / final_dir / "metrics.json"
if mj.exists():
    m = json.loads(mj.read_text(encoding="utf-8"))
    print("\\n=== KẾT QUẢ FINAL ===")
    print(json.dumps(m.get("best", {{}}), indent=2, ensure_ascii=False))
    print("Hyperparameters:", json.dumps(m.get("hyperparameters", {{}}),
                                         indent=2, ensure_ascii=False))""",
)

CELL_EVAL = code(
    """# ============ Đánh giá val/test + report.html ============
# CLI thật của `python -m src.evaluation`:
#   --face-ckpt / --audio-ckpt  (checkpoint từng nhánh)
#   --face-test-csv / --face-val-csv  (tương ứng nhánh mặt)
#   --audio-test-csv / --audio-val-csv (tương ứng nhánh tiếng)
#   --split {test,val}  --run-dir  --batch-size  --num-workers  --device
# (KHÔNG có --branch / --variant / --ckpt / --out)
import subprocess

final_dir = f"results/runs/final_{BRANCH}"
ckpt = f"{final_dir}/ckpt/best.pt"

# Tên tham số checkpoint/CSV phụ thuộc nhánh (mặt / tiếng)
_CKPT_ARG = "--face-ckpt" if BRANCH == "face" else "--audio-ckpt"
_TEST_ARG = "--face-test-csv" if BRANCH == "face" else "--audio-test-csv"
_VAL_ARG = "--face-val-csv" if BRANCH == "face" else "--audio-val-csv"

eval_cmd = [
    sys.executable, "-m", "src.evaluation",
    _CKPT_ARG, ckpt,
    _VAL_ARG, VAL_CSV,
    _TEST_ARG, TEST_CSV,
    "--split", "test",
    "--run-dir", f"results/runs/eval_{BRANCH}",
    "--batch-size", str(BATCH_SIZE),
    "--num-workers", str(NUM_WORKERS),
]
print("$ " + " ".join(eval_cmd))
r = subprocess.run(eval_cmd, cwd=REPO)
if r.returncode != 0:
    raise SystemExit(f"❌ Eval thất bại (code {r.returncode})")

rp_cmd = [
    sys.executable, "-m", "src.evaluation.visualize",
    "--run-dir", f"results/runs/eval_{BRANCH}",
]
r = subprocess.run(rp_cmd, cwd=REPO, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
rp = REPO / f"results/runs/eval_{BRANCH}/report.html"
if rp.exists():
    print(f"✅ report.html: {{rp.stat().st_size/1e6:.2f} MB")
else:
    print("⚠️ Không sinh được report.html:", (r.stderr or r.stdout or "")[-500:])

# Báo cáo tuning đầy đủ (baseline + final)
r = subprocess.run(
    [sys.executable, "-m", "src.evaluation.tuning_report",
     "--branch", BRANCH,
     "--trials-csv", f"results/tuning/{BRANCH}/trials.csv",
     "--out-dir", f"results/tuning/{BRANCH}",
     "--baseline-dir", f"results/runs/baseline_{BRANCH}",
     "--final-dir", final_dir],
    cwd=REPO, capture_output=True, text=True,
    encoding="utf-8", errors="replace")
print((r.stdout or "")[-1200:])""",
)

CELL_PLOTS = code(
    """# ============ Biểu đồ quan sát quá trình train ============
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(REPO))
from src.evaluation.visualize import plot_per_class_f1, plot_loss_curve

# --- đường cong train/val của baseline & final ---
# `plot_loss_curve(run_dir, output_path, title)` đọc `epochs.csv` trong run_dir
# (Trainer đã ghi sẵn mỗi epoch).
for label, d in (("baseline", f"results/runs/baseline_{BRANCH}"),
                 ("final", f"results/runs/final_{BRANCH}")):
    rd = REPO / d
    if not (rd / "epochs.csv").exists():
        continue
    p = plot_loss_curve(rd, REPO / f"results/curve_{BRANCH}_{label}.png",
                        title=f"Training curve — {{label}} ({{best_variant}})")
    print("  →", p)

# --- F1 từng lớp ---
# `src.evaluation` ghi `results/runs/eval_{BRANCH}/metrics.json` (schema branches/fusion)
# LƯU Ý: `plot_per_class_f1(per_class, title=..., output_path=...)` — phải gọi
# `output_path` bằng TỪ KHOÁ (tham số thứ 2 là `title`, không phải `output_path`).
mp = REPO / f"results/runs/eval_{BRANCH}/metrics.json"
if mp.exists():
    M = json.loads(mp.read_text(encoding="utf-8"))
    for br in ("face", "audio"):
        pc = ((M.get("branches") or {{}}).get(br) or {{}}).get("per_class") or []
        if pc:
            p = plot_per_class_f1(
                pc, output_path=REPO / f"results/f1_{BRANCH}_{{br}}.png",
                title=f"F1 / Precision / Recall theo lớp — {{br.upper()}}")
            print("  →", p)
    pc = (M.get("fusion") or {{}}).get("per_class") or []
    if pc:
        p = plot_per_class_f1(
            pc, output_path=REPO / f"results/f1_{BRANCH}_fusion.png",
            title="F1 / Precision / Recall theo lớp — FUSION")
        print("  →", p)

# --- so sánh tất cả trial tuning trên 1 biểu đồ ---
tc = REPO / f"results/tuning/{BRANCH}/trials.csv"
if tc.exists():
    import csv as _csv
    with open(tc, newline="", encoding="utf-8") as f:
        rows = [r for r in _csv.DictReader(f) if r.get("status") == "ok"]
    if rows:
        rows.sort(key=lambda r: float(r["val_f1_macro"]), reverse=True)
        ids = [int(r["trial_id"]) for r in rows]
        f1 = [float(r["val_f1_macro"]) for r in rows]
        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.scatter(ids, f1, c="#4C78A8", s=60, alpha=0.8, edgecolors="white")
        ax.scatter([ids[0]], [f1[0]], c="#E45756", s=190, zorder=5,
                   edgecolors="black", label=f"BEST trial #{ids[0]}")
        ax.axhline(float(np.mean(f1)), ls="--", c="gray",
                   label=f"mean = {{np.mean(f1):.4f}}")
        ax.set_xlabel("trial id"); ax.set_ylabel("val F1-macro")
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend()
        ax.set_title(f"Tuning trials — {BRANCH}")
        out = REPO / f"results/trials_{BRANCH}.png"
        plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()
        print("  →", out)

# --- baseline vs final ---
def _best(d):
    p = REPO / d / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("best", {{}})

b, f = _best(f"results/runs/baseline_{BRANCH}"), _best(f"results/runs/final_{BRANCH}")
if b and f:
    names = ["baseline", "final"]
    vals = [[b.get("val_f1_macro", 0), f.get("val_f1_macro", 0)],
            [b.get("val_accuracy", 0), f.get("val_accuracy", 0)]]
    x = np.arange(2); w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.4))
    r1 = ax.bar(x - w/2, vals[0], w, label="F1-macro", color="#54A24B")
    r2 = ax.bar(x + w/2, vals[1], w, label="accuracy", color="#4C78A8")
    for bars in (r1, r2):
        for bb in bars:
            ax.text(bb.get_x()+bb.get_width()/2, bb.get_height()+0.012,
                    f"{{bb.get_height():.4f}}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05)
    ax.set_ylabel("score"); ax.set_title("Baseline vs Final (val)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    out = REPO / f"results/compare_{BRANCH}.png"
    plt.tight_layout(); plt.savefig(out, dpi=120); plt.close()
    print("  →", out)

print("\\n✅ Hoàn tất biểu đồ")""",
)

CELL_SAVE_DRIVE = code(
    """# ============ Lưu lên Drive + tải về máy ============
if SAVE_TO_DRIVE:
    from google.colab import drive
    try:
        drive.mount('/content/drive')
    except Exception as exc:
        print("⚠️ Mount Drive lỗi:", exc)

    DRIVE_OUT = Path("/content/drive/MyDrive") / DRIVE_OUT_DIR
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    dst = DRIVE_OUT / f"{BRANCH}_{best_variant}"
    dst.mkdir(parents=True, exist_ok=True)

    # checkpoint
    for sub in (f"results/runs/final_{BRANCH}/ckpt",
                f"results/runs/baseline_{BRANCH}/ckpt"):
        s = REPO / sub
        if s.exists():
            for f in s.glob("*.pt"):
                shutil.copy2(f, dst / f"{Path(sub).parent.name}_{f.name}")
            print(f"✅ {sub} → {dst}")

    # toàn bộ kết quả
    for sub in (f"results/runs/final_{BRANCH}",
                f"results/runs/baseline_{BRANCH}",
                f"results/runs/eval_{BRANCH}",
                f"results/tuning/{BRANCH}"):
        s = REPO / sub
        if s.exists():
            shutil.copytree(s, dst / Path(sub).name, dirs_exist_ok=True)
            print(f"✅ {sub} → {dst / Path(sub).name}")

    print(f"\\n💾 Đã lưu: {{dst}}")
else:
    print("⏭ SAVE_TO_DRIVE=False")

# --- tải về máy ---
from google.colab import files as colab_files

out = REPO / f"results/export_{BRANCH}"
out.mkdir(parents=True, exist_ok=True)

for src, name in [
    (REPO / f"results/runs/eval_{BRANCH}/metrics.json", "metrics.json"),
    (REPO / f"results/runs/eval_{BRANCH}/report.html", "report.html"),
    (REPO / f"results/tuning/{BRANCH}/tuning_report.html", "tuning_report.html"),
    (REPO / f"results/tuning/{BRANCH}/trials.csv", "trials.csv"),
    (REPO / f"results/tuning/{BRANCH}/best_config.json", "best_config.json"),
]:
    if src.exists():
        shutil.copy2(src, out / name)

for p in (REPO / "results").glob(f"*{BRANCH}*.png"):
    shutil.copy2(p, out / p.name)
for p in (REPO / f"results/tuning/{BRANCH}/plots").glob("*.png"):
    shutil.copy2(p, out / f"tuning_{p.name}")

ck = REPO / f"results/runs/final_{BRANCH}/ckpt/best.pt"
if ck.exists():
    shutil.copy2(ck, out / "best.pt")

print("\\nFiles:", sorted(f.name for f in out.iterdir()))
print("\\n⬇️ Đang tải xuống:")
for f in sorted(out.iterdir()):
    if f.stat().st_size < 200 * 1024 * 1024:
        colab_files.download(str(f))
    else:
        print(f"  (bỏ qua {f.name} — quá lớn, đã lưu trên Drive)")""",
)


# ---------------------------------------------------------------- builders

def build(branch: str, variant: str, batch: int, n_trials: int,
          train_csv: str, val_csv: str, test_csv: str,
          leakage: bool, trial_epochs: int = 15, trial_patience: int = 10,
          variant_epochs: int = 5, final_epochs: int = 60,
          final_patience: int = 15, search: str = "grid") -> list[dict]:
    leak_block = ""
    if leakage:
        leak_block = """
print("\\n" + "=" * 60)
print("LEAKAGE SPEAKER (phải bằng 0)")
print("=" * 60)
spk = {sp: set(df["speaker"].astype(str)) for sp, df in dfs.items()}
leak = False
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    inter = spk[a] & spk[b]
    leak |= bool(inter)
    print(f"  {a} ∩ {b} = {len(inter):>4}  {'✅ OK' if not inter else '❌ RÒ'}")
    if inter:
        print(f"     ví dụ: {list(inter)[:5]}")
if leak:
    print("⚠️ CÓ LEAKAGE — số liệu đánh giá sẽ ảo")
"""

    cells = [
        md(f"# TUNING + BASELINE + TRAIN FINAL — nhánh {branch.upper()}",
           "",
           "Notebook chạy đầy đủ: baseline → tìm siêu tham số → chọn model tốt nhất "
           "→ train final 60 epoch.",
           "",
           "| Bước | Nội dung |",
           "|---|---|",
           "| 1 | Tải `data.7z` từ Google Drive (gdown) + giải nén |",
           "| 2 | Kiểm tra split" + (" + leakage speaker" if leakage else "") + " |",
           "| 3 | [Tiếng] Cache mel `.npy` — tăng tốc data ~60 lần |",
           "| 4 | **Baseline** — cấu hình mặc định, 40 epoch, patience 10 |",
           "| 5 | **Tuning** — 4 siêu tham số × 4 giá trị = 256 tổ hợp, 15 epoch/trial |",
           "| 6 | Báo cáo tuning (biểu đồ + HTML) |",
           "| 7 | So sánh model variant → **model tốt nhất** |",
           "| 8 | **Train final** — 60 epoch, patience 15 |",
           "| 9 | Đánh giá val/test + report.html + biểu đồ |",
           "",
           "> ⚠️ Sửa ô **CẤU HÌNH** (ô 4) trước khi chạy, rồi "
           "**Runtime → Run all**.",
           "",
           f"> 💡 Dữ liệu lấy tự động từ Drive: `data.7z` "
           f"(ID `{DRIVE_FILE_ID}`)."),
        md("## Ô 0 — Chuẩn bị môi trường"),
        CELL_SETUP,
        md("## Ô 1 — Clone repo"),
        CELL_CLONE,
        md("## Ô 2 — Cài thư viện"),
        CELL_PIP,
        md("## Ô 3 — Kiểm tra GPU"),
        CELL_GPU,
        md("## Ô 4 — CẤU HÌNH (sửa ở đây)"),
        CELL_CONFIG,
        md("## Ô 5 — TỐI ƯU CÔNG SUẤT cho T4 (TF32 + channels_last + AMP + compile)",
           "",
           "> Tự chọn `BATCH_SIZE` theo VRAM thật và `NUM_WORKERS` theo số vCPU "
           "của Colab. Nếu đã sửa 2 giá trị này ở ô CẤU HÌNH thì giữ nguyên. "
           "Mọi lệnh train phía sau đều tự bật `--optimize-perf`."),
        CELL_PERF,
        md("## Ô 6 — Tải data.7z tở Google Drive + giải nén"),
        CELL_DOWNLOAD,
        md("## Ô 7 — Kiểm tra dữ liệu"),
        CELL_CHECK,
        md("## Ô 8 — [Tiếng] Cache mel-spectrogram (tăng tốc ~60 lần)",
           "",
           "> Chỉ áp dụng cho nhánh **tiếng**. Tính mel 1 lần rồi lưu `.npy` — "
           "mỗi epoch sau đọc cache thay vì tính lại từ WAV. "
           "Tự bỏ qua với nhánh mặt."),
        CELL_MEL_CACHE,
        md("## Ô 9 — BASELINE (40 epoch, patience 10)"),
        CELL_BASELINE,
        md("## Ô 10 — TUNING siêu tham số (4 HP × 4 giá trị = 256 tổ hợp, 15 epoch/trial)",
           "",
           "> ⏳ Ô này chạy lâu nhất. Nếu Colab bị ngắt, **chạy lại ô này** — "
           "những trial đã hoàn thành sẽ được bỏ qua (`--resume-trials`)."),
        CELL_TUNING,
        md("## Ô 11 — Báo cáo tuning (biểu đồ)"),
        CELL_TUNING_REPORT,
        md("## Ô 12 — So sánh model variant → chọn model tốt nhất"),
        CELL_VARIANTS,
        md("## Ô 13 — TRAIN FINAL (60 epoch, patience 15)"),
        CELL_FINAL,
        md("## Ô 14 — Đánh giá val/test + report.html"),
        CELL_EVAL,
        md("## Ô 15 — Biểu đồ quan sát quá trình train"),
        CELL_PLOTS,
        md("## Ô 16 — Lưu Drive + tải về máy"),
        CELL_SAVE_DRIVE,
    ]

    out = []
    for c in cells:
        src = "".join(c.get("source", []))
        # 1) bao ve dict literal {{}} -> token rieng (truoc khi unescape)
        src = src.replace("{{}}", "@@DICT@@")
        # 2) unescape truoc: cac cell duoc viet nhu f-string nen {{ }} -> { }
        #    (lam truoc de placeholder trong comment cung duoc replace)
        src = src.replace("{{", "{").replace("}}", "}")
        # 3) thay placeholder that
        src = (src.replace("{BRANCH}", branch)
                  .replace("{VARIANT}", variant)
                  .replace("{BATCH_DEFAULT}", str(batch))
                  .replace("{SEARCH}", search)
                  .replace("{N_TRIALS}", str(n_trials))
                  .replace("{TRIAL_EPOCHS}", str(trial_epochs))
                  .replace("{TRIAL_PATIENCE}", str(trial_patience))
                  .replace("{VARIANT_EPOCHS}", str(variant_epochs))
                  .replace("{FINAL_EPOCHS}", str(final_epochs))
                  .replace("{FINAL_PATIENCE}", str(final_patience))
                  .replace("{TRAIN_CSV}", train_csv)
                  .replace("{VAL_CSV}", val_csv)
                  .replace("{TEST_CSV}", test_csv)
                  .replace("{DRIVE_FILE_ID}", DRIVE_FILE_ID)
                  .replace("{LEAKAGE_BLOCK}", leak_block))
        # 4) tra lai dict literal
        src = src.replace("@@DICT@@", "{}")
        c2 = dict(c)
        c2["source"] = src.splitlines(keepends=True)
        out.append(c2)

    out = inject_pathfix(out)
    return out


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
    print("Sinh notebook tuning Colab:")
    print("  Cấu hình: grid search (4 HP x 4 gia tri = 256 to hop), "
          "15 epoch/trial, final 60 epoch patience 15")

    face = build(
        branch="face", variant="resnet18_gray", batch=64, n_trials=0,
        train_csv="data/splits/face_hq_train.csv",
        val_csv="data/splits/face_hq_val.csv",
        test_csv="data/splits/face_hq_test.csv",
        leakage=False, trial_epochs=15, trial_patience=10,
        variant_epochs=5, final_epochs=60, final_patience=15,
        search="grid")
    save("tune_face_colab.ipynb", face)

    audio = build(
        branch="audio", variant="cnn_mel_4blocks", batch=32, n_trials=0,
        train_csv="data/splits/audio_wav_hq_train.csv",
        val_csv="data/splits/audio_wav_hq_val.csv",
        test_csv="data/splits/audio_wav_hq_test.csv",
        leakage=True, trial_epochs=15, trial_patience=10,
        variant_epochs=5, final_epochs=60, final_patience=15,
        search="grid")
    save("tune_audio_colab.ipynb", audio)


if __name__ == "__main__":
    main()
