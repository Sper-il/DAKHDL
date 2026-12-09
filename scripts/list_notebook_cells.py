"""Liệt kê các ô code của notebook tuning (để rà soát nhanh).

Chay: python scripts/list_notebook_cells.py [notebook.ipynb ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv):
    paths = argv or ["notebooks/tune_face_colab.ipynb",
                     "notebooks/tune_audio_colab.ipynb"]
    for rel in paths:
        p = REPO / rel
        if not p.is_file():
            print(f"!! khong co {p}")
            continue
        nb = json.loads(p.read_text(encoding="utf-8"))
        print("=" * 74)
        print(rel)
        print("=" * 74)
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            lines = [l for l in src.splitlines() if l.strip()]
            head = lines[0].strip() if lines else "(empty)"
            n = len(src.splitlines())
            print(f"  cell {i:>2}  ({n:>3} dong)  {head[:66]}")


if __name__ == "__main__":
    main(sys.argv[1:])
