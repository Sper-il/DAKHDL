"""Đóng gói data.7z cho Colab từ bộ HQ local.

Bộ dữ liệu ~27 GB không thể commit vào git (bị .gitignore), nên notebook
Colab phải nhận data qua `data.7z`. Script này đóng gói đúng thứ tự cấu
trúc mà notebook mong đợi:

    data.7z
    ├── data/splits/*.csv
    └── data/processed/{audio_wav_10k,face_10k}/...

Dùng:
    python scripts/build_data_archive.py             # nén tối đa (chậm, nhỏ hơn)
    python scripts/build_data_archive.py --fast      # nén nhanh (nhanh, lớn hơn)
    python scripts/build_data_archive.py --out D:/x.7z

Kiểm tra archive sau khi nén:
    7z l data.7z | head -30
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Thứ tự quan trọng: phải tạo "data/" ở cấp trên cùng của archive
INCLUDE = [
    "data/splits",
    "data/processed/audio_wav_10k",
    "data/processed/face_10k",
]

# Không đưa vào (dữ liệu sinh lại được, tốn dung lượng)
EXCLUDE = [
    "data/processed/audio_mel_cache/*",
    "data/processed/demo/*",
]


def find_7z() -> str:
    """Tìm executable 7-Zip trên Windows."""
    import shutil

    for name in ("7z", "7za", "7zr"):
        p = shutil.which(name)
        if p:
            return p
    for p in (
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ):
        if Path(p).exists():
            return p
    raise SystemExit(
        "❌ Không tìm thấy 7-Zip. Cài tại https://www.7-zip.org/ "
        "hoặc dùng WSL: apt install p7zip-full"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Đóng gói data.7z cho Google Colab")
    ap.add_argument("--out", default=str(REPO_ROOT.parent / "DAKHDL_data.7z"),
                    help="Đường dẫn file .7z đầu ra")
    ap.add_argument("--fast", action="store_true",
                    help="Nén nhanh (-mx=1) thay vì tối đa — nhanh hơn nhiều, file lớn hơn")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch, không nén")
    args = ap.parse_args()

    # Kiểm tra input có tồn tại
    missing = [p for p in INCLUDE if not (REPO_ROOT / p).exists()]
    if missing:
        print("❌ Thiếu thư mục nguồn:")
        for m in missing:
            print(f"   - {m}")
        print("\nChạy `python -m src.data.make_hq_splits` hoặc build data trước.")
        return 1

    total = 0
    n_files = 0
    for rel in INCLUDE:
        for f in (REPO_ROOT / rel).rglob("*"):
            if f.is_file():
                total += f.stat().st_size
                n_files += 1
    print(f"📦 Nguồn: {len(INCLUDE)} thư mục, {n_files:,} file, {total/1e9:.2f} GB")

    cmd = [find_7z(), "a", "-t7z",
           "-mx=1" if args.fast else "-mx=3",
           "-mmt=8", "-bso0", "-bsp0",
           args.out] + INCLUDE
    for ex in EXCLUDE:
        cmd += ["-x!" + ex]

    print(f"→ Lệnh: {' '.join(cmd)}")
    if args.dry_run:
        return 0

    out_path = Path(args.out)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if r.returncode != 0:
        print("❌ 7z thất bại")
        return 1

    size = out_path.stat().st_size
    mins = (time.time() - t0) / 60
    print(f"\n✅ Xong: {out_path}")
    print(f"   Kích thước: {size/1e9:.2f} GB (gốc {total/1e9:.2f} GB)")
    print(f"   Thời gian: {mins:.1f} phút")
    print("\n📤 Upload lên Google Drive, rồi trên Colab chạy ô tải data.")
    print("   Hoặc đặt thẳng vào /content/data_archive/data.7z trên Colab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
