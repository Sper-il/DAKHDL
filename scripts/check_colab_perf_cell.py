"""Kiem tra nhanh o 'Toi uu cong suat' cua notebook tune tren Colab.

Muc dich: bat loi runtime trong o nay ma KHONG can train that (train 30 trial
qua lau). Script nao chay o co import src.training.colab_perf nen day la noi
dung xung dot giua notebook va code repo.

Chay: python scripts/check_colab_perf_cell.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

NOTEBOOKS = ["notebooks/tune_face_colab.ipynb", "notebooks/tune_audio_colab.ipynb"]

# Bien mo truong gia lap Colab T4
GLOBALS = {
    "BRANCH": "face",
    "BATCH_SIZE": None,
    "NUM_WORKERS": None,
    "REPO": REPO_ROOT,
}

failures: list[str] = []


def run_cell(src: str, name: str) -> None:
    """Chay 1 code cell, bat loi neu co."""
    g = dict(GLOBALS)
    g["__name__"] = "__main__"
    try:
        exec(compile(src, f"<{name}>", "exec"), g)
    except Exception:
        failures.append(
            "%s\n%s" % (name, traceback.format_exc().split("\n")[-6:])
        )


def main() -> int:
    for nb_rel in NOTEBOOKS:
        nb_path = REPO_ROOT / nb_rel
        if not nb_path.exists():
            print("  [!] thieu %s" % nb_rel)
            continue
        with open(nb_path, encoding="utf-8") as f:
            nb = json.load(f)

        print("\n" + "=" * 66)
        print(nb_rel)
        print("=" * 66)

        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if "setup_colab_perf" not in src:
                continue

            print("  cell %d — chay o 'Toi uu cong suat'..." % i)
            # Vo layout print de output gon
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_cell(src, "%s cell %d" % (nb_rel, i))
            out = buf.getvalue()
            for ln in out.split("\n"):
                if ln.strip():
                    print("     " + ln)
            print("     -> OK")

    if failures:
        print("\n" + "=" * 66)
        print("FAIL — %d loi" % len(failures))
        print("=" * 66)
        for f_ in failures:
            print("  " + f_)
        return 1

    print("\nKET QUA: TAT CA OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
