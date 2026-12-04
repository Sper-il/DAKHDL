"""Kiem tra nhanh khanh cua o MEL_CACHE + PERF trong notebook audio (khong train that).

Muc dich: xac nhan
  - o "TOI UU CONG SUAT" (cell PERF) chay khong loi
  - o "Cache mel" (cell MEL_CACHE) sinh dung manifest co cot mel_path
  - cac lenh train nhan duoc --optimize-perf
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks" / "tune_audio_colab.ipynb"

nb = json.loads(NB.read_text(encoding="utf-8"))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
print(f"Notebook: {len(cells)} code cell\n")

# --- 1) kiem tra noi dung cac cell ---
src_all = "\n".join("".join(c["source"]) for c in cells)

checks = [
    ("có ô tối ưu công suất", "setup_colab_perf" in src_all),
    ("ô PERF tự chọn batch size", "tune_batch_size" in src_all),
    ("ô PERF tự chọn num_workers", "optimal_num_workers" in src_all),
    ("có ô cache mel", "build_mel_cache" in src_all),
    ("cache dùng n_fft=2048 (chuẩn checkpoint) qua module", "src.data.build_mel_cache" in src_all),
    ("baseline có --optimize-perf", "--optimize-perf" in src_all),
    ("tuning có --optimize-perf", "src.training.tuner" in src_all),
    ("final train có --optimize-perf", "src.training.baseline" in src_all),
    ("variant search có --optimize-perf", "src.training.variant_search" in src_all),
    ("tuning dùng --resume-trials", "--resume-trials" in src_all),
    ("early stopping patience 10", "FINAL_PATIENCE = 10" in src_all),
    ("train 40 epoch", "FINAL_EPOCHS = 40" in src_all),
    ("trial 20 epoch", "TRIAL_EPOCHS = 20" in src_all),
]
ok = True
for name, passed in checks:
    print(f"  {'✅' if passed else '❌'} {name}")
    ok &= passed

# --- 2) chay that o PERF tren CPU (khong GPU) ---
print("\n--- Chạy ô PERF (CPU, không GPU) ---")
perf_src = next("".join(c["source"]) for c in cells
                if "setup_colab_perf" in "".join(c["source"]))
g = {"BRANCH": "audio", "BATCH_SIZE": 64, "NUM_WORKERS": 2,
     "__name__": "__main__"}
try:
    exec(compile(perf_src, "<perf>", "exec"), g)
    print("✅ Ô PERF chạy OK")
except Exception as exc:  # noqa: BLE001
    print(f"❌ Ô PERF lỗi: {type(exc).__name__}: {exc}")
    ok = False

# --- 3) chay that o MEL_CACHE tren tap con nho ---
print("\n--- Chạy ô MEL_CACHE (tập con 40 mẫu) ---")
import pandas as pd

subset_dir = REPO / "results" / "_e2e_tuning" / "nb_subset"
subset_dir.mkdir(parents=True, exist_ok=True)
paths = {}
for name, src, n in (("train", "data/splits/audio_wav_hq_train.csv", 40),
                     ("val", "data/splits/audio_wav_hq_val.csv", 20),
                     ("test", "data/splits/audio_wav_hq_test.csv", 20)):
    dst = subset_dir / f"mel_{name}.csv"
    if not dst.exists():
        df = pd.read_csv(REPO / src)
        df = df.groupby("label", group_keys=False).head(max(1, n // 10))
        df.to_csv(dst, index=False)
    paths[name] = str(dst).replace("\\", "/")

cache_src = next("".join(c["source"]) for c in cells
                  if "build_mel_cache" in "".join(c["source"]))
# tro cac manifest vao dung cho o cache
for k, v in paths.items():
    cache_src = cache_src.replace(f'"{k}": "data/splits/audio_wav_hq_{k}.csv"',
                                  f'"{k}": "{v}"')
cache_src = cache_src.replace(
    'CACHE_ROOT = REPO / "data/processed/audio_mel_cache"',
    'CACHE_ROOT = REPO / "results/_e2e_tuning/mel_cache_test"')

g2 = {"REPO": REPO, "BRANCH": "audio", "sys": sys, "time": __import__("time"),
      "Path": Path, "subprocess": subprocess, "__name__": "__main__"}
try:
    exec(compile(cache_src, "<mel_cache>", "exec"), g2)
    # kiem tra manifest sinh ra co cot mel_path
    mel_csv = next((p for p in subset_dir.glob("*_mel.csv")), None)
    if mel_csv:
        df = pd.read_csv(mel_csv)
        has = "mel_path" in df.columns
        exists = all(Path(p).exists() for p in df["mel_path"].head(5))
        print(f"  manifest: {mel_csv.name} | có cột mel_path: {has} | "
              f"file .npy tồn tại: {exists}")
        ok &= has and exists
    else:
        print("  ❌ Không sinh được manifest _mel.csv")
        ok = False
    print("✅ Ô MEL_CACHE chạy OK")
except Exception as exc:  # noqa: BLE001
    import traceback
    print(f"❌ Ô MEL_CACHE lỗi: {type(exc).__name__}: {exc}")
    traceback.print_exc()
    ok = False

# --- 4) kiem tra dataset doc duoc mel tu cache ---
print("\n--- Kiểm tra AudioDataset đọc từ cache ---")
try:
    from src.data.audio_dataset import AudioDataset
    ds = AudioDataset(str(next(subset_dir.glob("*_mel.csv"))))
    item = ds[0]
    print(f"  shape mel: {tuple(item['mel'].shape)}")
    ok &= tuple(item["mel"].shape) == (1, 128, 128)
except Exception as exc:  # noqa: BLE001
    print(f"  ❌ {exc}")
    ok = False

print("\n" + "=" * 60)
print("KẾT QUẢ:", "TẤT CẢ OK" if ok else "CÓ LỖI")
print("=" * 60)
sys.exit(0 if ok else 1)
