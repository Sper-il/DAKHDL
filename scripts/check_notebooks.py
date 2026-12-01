"""Kiem tra 2 notebook Colab: JSON hop le + syntax cac cell Python."""
import ast
import json
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[1] / "notebooks"
FILES = ["train_face_colab.ipynb", "train_audio_colab.ipynb"]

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
            # bỏ dòng shell (!...) và magic
            py_lines = [ln for ln in src.split("\n")
                        if not ln.strip().startswith(("!", "%"))]
            code = "\n".join(py_lines)
            # thay f-string trong !shell bằng placeholder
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
