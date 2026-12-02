"""Kiem tra o 'Tai data.7z' cua notebook tune: phat hien data.7z da co san.

Khong tai gi (4 GB) — chi kiem tra logic:
  1. File data.7z o /content/data.7z duoc nhan dien
  2. File .7z o duong dan tu environment DATA_7Z duoc nhan dien
  3. Khong co file nao -> bao loi ro rang (khong crash)

Chay: python scripts/check_colab_data_cell.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

NOTEBOOKS = ["notebooks/tune_face_colab.ipynb", "notebooks/tune_audio_colab.ipynb"]


def _cell_source(nb_rel: str, marker: str) -> str:
    nb_path = REPO_ROOT / nb_rel
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)
    for c in nb["cells"]:
        src = "".join(c["source"])
        if marker in src:
            return src
    raise SystemExit(f"[!] khong tim thay cell chua '{marker}' trong {nb_rel}")


def main() -> int:
    failures: list[str] = []

    for nb_rel in NOTEBOOKS:
        src = _cell_source(nb_rel, "def download_archive()")

        # --- Test 1: ham _find_local_archive tim dung file ---
        # Tach phan dinh nghia ham ra khoi phan chay thu (if download_archive())
        head = src.split("if download_archive():")[0]

        ns: dict = {"__name__": "__test__", "Path": Path, "os": os, "re": re}
        exec(compile(head, "<cell>", "exec"), ns)

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "data.7z"
            archive.write_bytes(b"x" * 2_000_000)  # gia lap file > 1 MB

            # 1a. qua bien moi truong
            os.environ["DATA_7Z"] = str(archive)
            found = ns["_find_local_archive"]()
            if found != archive:
                failures.append(f"{nb_rel}: DATA_7Z khong duoc nhan dien")
            else:
                print(f"  OK  {nb_rel}: DATA_7Z -> {found.name}")
            del os.environ["DATA_7Z"]

            # 1b. khong co file -> None
            ns2: dict = {"__name__": "__test__", "Path": Path, "os": os, "re": re}
            exec(compile(head, "<cell>", "exec"), ns2)
            if ns2["_find_local_archive"]() is not None:
                failures.append(f"{nb_rel}: phai tra None khi khong co data.7z")
            else:
                print(f"  OK  {nb_rel}: khong co data.7z -> None")

            # 1c. file qua nho (< 1 MB) -> bo qua
            small = Path(tmp) / "small.7z"
            small.write_bytes(b"x" * 100)
            os.environ["DATA_7Z"] = str(small)
            ns3: dict = {"__name__": "__test__", "Path": Path, "os": os, "re": re}
            exec(compile(head, "<cell>", "exec"), ns3)
            if ns3["_find_local_archive"]() is not None:
                failures.append(f"{nb_rel}: file < 1 MB phai bi bo qua")
            else:
                print(f"  OK  {nb_rel}: file < 1 MB -> None")
            del os.environ["DATA_7Z"]

    if failures:
        print("\nFAIL:")
        for f_ in failures:
            print("  - " + f_)
        return 1
    print("\nKET QUA: TAT CA OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
