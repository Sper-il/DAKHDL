"""Kiem tra 4 notebook Colab: JSON hop le + syntax cac cell Python."""
import ast
import json
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
FILES = ["train_face_colab.ipynb", "train_audio_colab.ipynb",
         "tune_face_colab.ipynb", "tune_audio_colab.ipynb"]

all_ok = True
for fn in FILES:
    p = NB / fn
    print(f"\n{'='*66}\n{fn}\n{'='*66}")
    if not p.exists():
        print(f"  ✗ KHÔNG TỒN TẠI: {p}")
        all_ok = False
        continue
    try:
        nb = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"  ✗ JSON KHÔNG HỢP LỆ: {e}")
        all_ok = False
        continue
    print(f"  ✓ JSON hợp lệ — {len(nb['cells'])} cell")
    print(f"  nbformat={nb.get('nbformat')}.{nb.get('nbformat_minor')}  "
          f"kernel={nb.get('metadata', {}).get('kernelspec', {}).get('name')}")

    n_code = n_md = 0
    errs = []
    for i, c in enumerate(nb["cells"]):
        src = c["source"]
        src = "".join(src) if isinstance(src, list) else src
        if c["cell_type"] == "code":
            n_code += 1
            # Bo dong shell (!...) va magic; noi tiep dau dong "!" cuoi bang \
            # voi dong sau de tranh loi indent gia
            py_lines = []
            prev_cont = False
            for ln in src.split("\n"):
                stripped = ln.strip()
                if stripped.startswith(("!", "%")):
                    # dong shell co the noi tiep bang "..." o cuoi
                    prev_cont = stripped.endswith("\\")
                    continue
                if prev_cont and py_lines:
                    # noi dong nay vao dong shell da lo -> bo qua (shell, khong phai python)
                    prev_cont = False
                    continue
                prev_cont = False
                py_lines.append(ln)
            code = "\n".join(py_lines)
            try:
                ast.parse(code)
            except SyntaxError as e:
                errs.append(f"    cell {i}: {e.msg} (dòng {e.lineno})")
        elif c["cell_type"] == "markdown":
            n_md += 1
    print(f"  code cell={n_code}  markdown cell={n_md}")
    if errs:
        all_ok = False
        print("  ✗ LỖI SYNTAX:")
        for e in errs:
            print(e)
    else:
        print("  ✓ Tất cả code cell parse được")

print(f"\n{'='*66}")
print("KẾT QUẢ:", "TẤT CẢ OK" if all_ok else "CÓ LỖI")
sys.exit(0 if all_ok else 1)
