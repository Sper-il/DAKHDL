"""Rà soát tĩnh 2 notebook tuning Colab: CLI, đường dẫn, biến.

Chay: python scripts/check_tuning_notebooks.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["notebooks/tune_face_colab.ipynb",
             "notebooks/tune_audio_colab.ipynb"]

# CLI that co that cho phep cua tung module
ALLOWED_CLI = {
    "src.training.baseline": {
        "--branch", "--mode", "--train-csv", "--val-csv", "--test-csv",
        "--epochs", "--patience", "--variant", "--best-config", "--out-dir",
        "--batch-size", "--num-workers", "--seed", "--optimize-perf",
    },
    "src.training.tuner": {
        "--branch", "--space", "--model-config", "--train-csv", "--val-csv",
        "--trials", "--search", "--epochs", "--patience", "--batch-size",
        "--variant", "--num-workers", "--seed", "--grad-clip", "--out-dir",
        "--resume-trials", "--optimize-perf",
    },
    "src.training.variant_search": {
        "--branch", "--best-config", "--space", "--model-config", "--train-csv",
        "--val-csv", "--epochs", "--patience", "--batch-size", "--num-workers",
        "--seed", "--out-dir", "--only", "--optimize-perf",
    },
    "src.evaluation": {
        "--eval-config", "--face-ckpt", "--audio-ckpt", "--face-test-csv",
        "--audio-test-csv", "--face-val-csv", "--audio-val-csv",
        "--data-root", "--split", "--run-dir", "--w-face", "--method",
        "--seed", "--batch-size", "--num-workers", "--device",
    },
    "src.evaluation.tuning_report": {
        "--branch", "--trials-csv", "--out-dir", "--baseline-dir",
        "--final-dir", "--best-config",
    },
    "src.evaluation.visualize": {"--run-dir", "--template", "--no-html",
                                 "--project"},
    "src.data.build_mel_cache": {
        "--train-csv", "--val-csv", "--test-csv", "--cache-root",
        "--workers", "--limit",
    },
}


def cell_sources(nb: dict) -> list[tuple[int, str]]:
    out = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            out.append((i, "".join(c["source"])))
    return out


def check_cli(blob: str) -> list[str]:
    """Soi cac lenh subprocess goi module CLI -> tham so la duoc phep."""
    problems = []
    # module -> list args (theo thu tu xuat hien trong list lenh)
    for mod, allowed in ALLOWED_CLI.items():
        for m in re.finditer(r'"-m",\s*"' + re.escape(mod) + r'"', blob):
            start = blob.rfind("[", 0, m.start())
            end = blob.find("]", m.end())
            chunk = blob[start:end + 1] if start != -1 and end != -1 else ""
            args = re.findall(r'"(--[a-z0-9\-]+)"', chunk)
            for a in args:
                if a not in allowed:
                    problems.append(f"{mod}: tham so KHONG HOP LE {a}")
    return problems


def strip_magics(src: str) -> str:
    """Loại dòng magic của Colab (`!cmd`, `%magic`) để parse được bằng ast."""
    out = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("!") or s.startswith("%"):
            out.append("pass")
        else:
            out.append(line)
    return "\n".join(out)


def check_syntax(cells) -> list[str]:
    problems = []
    for idx, src in cells:
        try:
            ast.parse(strip_magics(src))
        except SyntaxError as e:
            problems.append(f"cell {idx}: SyntaxError {e.msg} (dong {e.lineno})")
    return problems


def main() -> int:
    bad = 0
    for rel in NOTEBOOKS:
        p = REPO / rel
        nb = json.loads(p.read_text(encoding="utf-8"))
        cells = cell_sources(nb)
        blob = "\n".join(s for _, s in cells)
        print("=" * 72)
        print(rel, f"| {len(nb['cells'])} cells")
        print("=" * 72)

        probs = check_syntax(cells) + check_cli(blob)
        if probs:
            bad += 1
            for x in probs:
                print("  [LOI]", x)
        else:
            print("  [OK] cu phap + CLI hop le")

        csvs = sorted(set(re.findall(r"data/splits/[A-Za-z0-9_]+\.csv", blob)))
        print("  CSV:", ", ".join(csvs) if csvs else "(khong co)")

        # bien ton tai sau khi chay het cac cell
        assigned = set()
        for _, s in cells:
            for node in ast.walk(ast.parse(strip_magics(s))):
                if isinstance(node, ast.Name) and isinstance(
                        node.ctx, ast.Store):
                    assigned.add(node.id)
        used = {n.id for n in ast.walk(ast.parse(strip_magics(blob)))
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        defined = {n.id for n in ast.walk(ast.parse(strip_magics(blob)))
                   if isinstance(n, ast.Name) and isinstance(
                       n.ctx, (ast.Store, ast.Del))}
        builtin = set(dir(__builtins__)) if isinstance(
            __builtins__, dict) is False else set(__builtins__.keys())
        undef = sorted(used - defined - builtin - {
            "REPO", "Path", "os", "sys", "shutil", "subprocess", "time",
            "json", "math", "re", "pd", "Counter", "torch", "matplotlib",
            "plt", "np", "csv", "_csv", "drive", "colab_files", "display",
            "HTML", "build_train_face_transform", "build_val_face_transform",
            "SpecAugment", "build_model", "RAW_WAVEFORM_VARIANTS", "Trainer",
            "fuse_probs", "FUSION_METHODS", "class_names", "class_names_vi",
            "pick_device", "build_branch_model", "build_pair_loader",
            "infer_num_classes", "load_branch_data", "load_ckpt",
            "make_pairs", "predict_probs", "_split_csv", "collect_pair_probs",
            "evaluate_branch", "evaluate_by_source",
            "evaluate_fusion_weights", "measure_latency", "summarize_probs",
        })
        if undef:
            print("  [!] bien co the chua dinh nghia:", ", ".join(undef))
        else:
            print("  [OK] khong co bien nao chua dinh nghia")

    print("=" * 72)
    print("KET QUA:", "CO LOI" if bad else "TAT CA 2 NOTEBOOK SAN SANG")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
