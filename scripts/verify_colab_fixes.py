"""Kiểm chứng các fix cho Colab T4 (không chạy train, chỉ forward/load logic).

Chay: python scripts/verify_colab_fixes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OK = 0
FAIL = 0


def check(label: str, cond: bool, extra: str = "") -> None:
    global OK, FAIL
    if cond:
        OK += 1
        print(f"  [OK]   {label} {extra}")
    else:
        FAIL += 1
        print(f"  [LOI]  {label} {extra}")


def main() -> int:
    print("=" * 74)
    print("1) Resolve duong dan tuyet doi Windows -> tuong doi (Windows/Linux/Colab)")
    print("=" * 74)
    from src.data.face_dataset import _resolve_path as resolve_face
    from src.data.audio_dataset import AudioDataset
    from src.data.build_mel_cache import _resolve_wav_path

    # `AudioDataset._resolve_path` la method -> goi qua instance rong
    _ds = AudioDataset.__new__(AudioDataset)
    resolve_audio = _ds._resolve_path

    for raw in ["E:/DAKHDL/data/processed/face_10k/train/00_angry/x.png",
                r"E:\DAKHDL\data\processed\audio_wav_10k\train\train_0_1.wav"]:
        r1 = resolve_face(raw)
        r2 = resolve_audio(raw)
        r3 = _resolve_wav_path(raw)
        check("resolve giong nhau (face/audio/mel-cache)",
              r1 == r2 == r3, f"-> {r1}")

    print()
    print("=" * 74)
    print("2) input_size tu model_config.yaml -> build_model")
    print("=" * 74)
    from src.models.architecture import build_model

    mc = yaml.safe_load((REPO / "configs" / "model_config.yaml")
                        .read_text(encoding="utf-8"))
    face_cfg = mc["face"]
    m = build_model("face", variant=face_cfg["variant"],
                    num_classes=face_cfg["num_classes"], pretrained=False,
                    dropout=face_cfg["dropout"],
                    input_size=int(face_cfg["input_size"]))
    check("FaceCNN.input_size == 96", m.input_size == 96, f"-> {m.input_size}")

    import torch
    m.eval()
    with torch.no_grad():
        out = m(torch.randn(2, 1, 48, 48))
    check("forward 48x48 -> (2, 7)", tuple(out.shape) == (2, 7),
          f"-> {tuple(out.shape)}")

    # state_dict phai giong het voi checkpoint (input_size khong anh huong)
    k = set(m.state_dict().keys())
    check("state_dict co 'backbone.conv1.weight' (1 kenh)",
          "backbone.conv1.weight" in k
          and m.state_dict()["backbone.conv1.weight"].shape[1] == 1)

    print()
    print("=" * 74)
    print("3) Tuner / Baseline truyen dung input_size")
    print("=" * 74)
    for f in ("src/training/tuner.py", "src/training/baseline.py",
              "src/evaluation/__main__.py", "src/evaluation/fusion_eval.py",
              "src/evaluation/data.py"):
        txt = (REPO / f).read_text(encoding="utf-8")
        check(f"{f} co truyen input_size", "input_size=" in txt)

    print()
    print("=" * 74)
    print("4) Manifest dung bo 7 lop (khop model num_classes=7)")
    print("=" * 74)
    import pandas as pd
    for name, rel in (("face", "data/splits/face_hq_train.csv"),
                      ("audio", "data/splits/audio_wav_hq_train.csv")):
        p = REPO / rel
        if not p.exists():
            print(f"  [BO QUA] {rel} khong co tren may (chi tren Colab)")
            continue
        df = pd.read_csv(p)
        mx = int(df["label"].max())
        check(f"{name}: max label <= 6 (7 lop)", mx <= 6, f"-> max={mx}")

    print()
    print("=" * 74)
    print("5) CLI cua tung module khop voi notebook")
    print("=" * 74)
    import subprocess
    checks = [
        ("src.training.tuner", ["--branch", "--space", "--train-csv",
                                "--val-csv", "--trials", "--search", "--epochs",
                                "--patience", "--batch-size", "--variant",
                                "--num-workers", "--seed", "--out-dir",
                                "--resume-trials", "--optimize-perf"]),
        ("src.training.baseline", ["--branch", "--mode", "--train-csv",
                                   "--val-csv", "--epochs", "--patience",
                                   "--variant", "--best-config", "--out-dir",
                                   "--batch-size", "--num-workers", "--seed",
                                   "--optimize-perf"]),
        ("src.training.variant_search", ["--branch", "--best-config", "--space",
                                         "--train-csv", "--val-csv", "--epochs",
                                         "--patience", "--batch-size",
                                         "--num-workers", "--seed", "--out-dir",
                                         "--optimize-perf"]),
        ("src.evaluation", ["--face-ckpt", "--audio-ckpt", "--face-test-csv",
                            "--audio-test-csv", "--face-val-csv",
                            "--audio-val-csv", "--split", "--run-dir",
                            "--batch-size", "--num-workers"]),
        ("src.evaluation.tuning_report", ["--branch", "--trials-csv",
                                          "--out-dir", "--baseline-dir",
                                          "--final-dir"]),
        ("src.evaluation.visualize", ["--run-dir"]),
        ("src.data.build_mel_cache", ["--train-csv", "--val-csv", "--test-csv",
                                      "--cache-root", "--workers"]),
    ]
    for mod, args in checks:
        r = subprocess.run([sys.executable, "-m", mod, "--help"],
                           capture_output=True, text=True, cwd=str(REPO),
                           encoding="utf-8", errors="replace")
        h = (r.stdout or "") + (r.stderr or "")
        missing = [a for a in args if a not in h]
        check(f"{mod} --help co du tham so", not missing,
              f"thieu: {missing}" if missing else "")

    print()
    print("=" * 74)
    print("6) Fallback cache mel (D-24): .npy thieu -> trich lai tu WAV")
    print("=" * 74)
    ad = (REPO / "src/data/audio_dataset.py").read_text(encoding="utf-8")
    check("audio_dataset.py co _load_mel_npy_or_fallback",
          "_load_mel_npy_or_fallback" in ad)
    check("audio_dataset.py co _mel_from_wav_fallback",
          "_mel_from_wav_fallback" in ad)
    check("bắt được EOFError (file .npy rỗng)",
          "EOFError" in ad)
    check("fallback dùng chuẩn mel canonical (wav_sang_mel_128)",
          "wav_sang_mel_128" in ad)
    check("cảnh báo chỉ 1 lần (_warned_missing_npy)",
          "_warned_missing_npy" in ad)

    bmc = (REPO / "src/data/build_mel_cache.py").read_text(encoding="utf-8")
    check("build_mel_cache ghi cột mel_ok", "mel_ok" in bmc)
    check("build_mel_cache cảnh báo số file .npy thiếu",
          "CHƯA có" in bmc or "chưa có" in bmc.lower())

    # notebook phải có ô kiểm tra cache
    for nb_name in ("tune_audio_colab.ipynb",):
        nb = json.loads((REPO / "notebooks" / nb_name).read_text(encoding="utf-8"))
        src_all = "\n".join("".join(c.get("source", []))
                            for c in nb.get("cells", []))
        check(f"{nb_name} co o kiem tra cache mel",
              "KIỂM TRA CACHE MEL" in src_all)
        check(f"{nb_name} bao loi fallback khi .npy thieu",
              "TỰ TRÍCH LẠI" in src_all)

    print()
    print("=" * 74)
    print(f"KET QUA: OK={OK}  FAIL={FAIL}")
    print("=" * 74)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
