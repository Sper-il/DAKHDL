"""Kiem tra end-to-end pipeline tren CPU (nhanh): train -> eval -> report.html.

Muc dich: dam bao notebook Colab khong loi khi chay.
Chay: python scripts/check_pipeline_e2e.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
py = sys.executable
RUN = REPO / "results" / "_e2e_check"

ALL_OK = True


def step(name: str, cmd: list[str], timeout: int = 900) -> bool:
    global ALL_OK
    print(f"\n{'=' * 66}\n>>> {name}\n{'=' * 66}")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout,
                       env={**__import__("os").environ,
                            "PYTHONPATH": str(REPO),
                            "PYTHONIOENCODING": "utf-8"})
    dt = time.time() - t0
    if r.returncode != 0:
        print(f"✗ FAIL ({dt:.1f}s)")
        print((r.stdout or "")[-2500:])
        print((r.stderr or "")[-3000:])
        ALL_OK = False
        return False
    print(f"✓ OK ({dt:.1f}s)")
    tail = (r.stdout or "").strip().split("\n")[-12:]
    for ln in tail:
        print("   ", ln)
    return True


def main():
    global ALL_OK
    if RUN.exists():
        shutil.rmtree(RUN, ignore_errors=True)
    RUN.mkdir(parents=True, exist_ok=True)

    # 1) train sanity (2 epoch, 32 mau)
    ok = step("TRAIN sanity — face", [
        py, "-m", "src.training", "--branch", "face",
        "--variant", "resnet50_gray_nopretrain",
        "--train-csv", "data/splits/face_hq_train.csv",
        "--val-csv", "data/splits/face_hq_val.csv",
        "--epochs", "2", "--sanity",
        "--run-dir", str(RUN / "train_face"),
    ])
    if not ok:
        return 1

    # 2) kiem tra artifact cua trainer theo skill
    print("\n" + "=" * 66)
    print(">>> KIEM TRA ARTIFACT (skill: logs.txt, metrics.json, plots/)")
    print("=" * 66)
    td = RUN / "train_face"
    for f in ["logs.txt", "metrics.json", "config.yaml",
              "plots/loss_curve.png"]:
        exists = (td / f).exists()
        size = (td / f).stat().st_size if exists else 0
        print(f"  {'✓' if exists else '✗'} {f} ({size:,} bytes)")
        ALL_OK &= exists

    m = json.loads((td / "metrics.json").read_text(encoding="utf-8"))
    print(f"  ✓ metrics.json history={len(m.get('history', []))} epoch")
    print(f"  ✓ best val_f1_macro={m.get('best', {}).get('val_f1_macro')}")
    if not m.get("history"):
        print("  ✗ history rong")
        ALL_OK = False

    # 3) eval tren checkpoint vua train
    ck = REPO / "models" / "checkpoints" / "face" / "best.pt"
    if not ck.exists():
        print(f"  ✗ khong co checkpoint {ck}")
        return 1
    ok = step("EVAL — face", [
        py, "-m", "src.evaluation", "--branch", "face",
        "--variant", "resnet50_gray_nopretrain",
        "--ckpt", str(ck),
        "--val-csv", "data/splits/face_hq_val.csv",
        "--test-csv", "data/splits/face_hq_test.csv",
        "--run-dir", str(RUN / "eval_face"),
        "--out", str(RUN / "eval_face" / "metrics.json"),
        "--batch-size", "64",
    ])
    if not ok:
        return 1

    # 4) render report.html
    ok = step("REPORT html", [
        py, "-m", "src.evaluation.visualize_html",
        "--run-dir", str(RUN / "eval_face"),
        "--out", str(RUN / "eval_face" / "report.html"),
    ])
    if not ok:
        return 1

    rp = RUN / "eval_face" / "report.html"
    if rp.exists():
        sz = rp.stat().st_size / 1e6
        txt = rp.read_text(encoding="utf-8")
        # kiem tra offline: khong co http/https tai nguyen
        import re
        ext = re.findall(r'(?:src|href)=[\'"]https?://[^\'"]+', txt)
        print(f"  report.html: {sz:.2f} MB")
        print(f"  {'✓' if not ext else '✗'} offline (khong tai tai nguyen): "
              f"{len(ext)} vi tri")
        ALL_OK &= not ext
        for need in ["Kết quả so với target", "Ma trận nhầm lẫn",
                     "Chi tiết theo lớp", "Phân tích lỗi", "Hiệu năng"]:
            ok2 = need in txt
            print(f"  {'✓' if ok2 else '✗'} co muc: {need}")
            ALL_OK &= ok2

    print("\n" + "=" * 66)
    print("KẾT QUẢ:", "TẤT CẢ OK" if ALL_OK else "CÓ LỖI")
    print("=" * 66)
    return 0 if ALL_OK else 1


if __name__ == "__main__":
    sys.exit(main())
