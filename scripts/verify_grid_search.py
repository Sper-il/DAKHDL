"""Kiem chung grid search moi: 4 HP x 4 gia tri = 256 to hop, deterministic.

Chay: python scripts/verify_grid_search.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.training.tuner import BRANCH_HP, build_grid_plan, build_trial_plan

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
    space = yaml.safe_load((REPO / "configs/tuning_space.yaml")
                           .read_text(encoding="utf-8"))

    print("=" * 70)
    print("1) Khong gian: 4 HP x 4 gia tri moi nhanh")
    print("=" * 70)
    for branch in ("face", "audio"):
        b = space[branch]
        hp = b["hyperparameters"]
        check(f"{branch}: dung 4 siêu tham so",
              len(hp) == 4, f"-> {list(hp)}")
        check(f"{branch}: BRANCH_HP khop config",
              set(BRANCH_HP[branch]) == set(hp),
              f"code={BRANCH_HP[branch]}")
        for name, vals in hp.items():
            check(f"{branch}.{name} co 4 gia tri", len(vals) == 4,
                  f"-> {vals}")

    print()
    print("=" * 70)
    print("2) Grid plan: 256 to hop, khong trung lap, deterministic")
    print("=" * 70)
    for branch in ("face", "audio"):
        b = space[branch]
        plan = build_grid_plan(b, BRANCH_HP[branch])
        check(f"{branch}: 256 trial", len(plan) == 256, f"-> {len(plan)}")
        combos = {tuple(p[h] for h in BRANCH_HP[branch]) for p in plan}
        check(f"{branch}: 256 to hop KHAC NHAU", len(combos) == 256,
              f"-> {len(combos)}")
        ids = [p["_trial_id"] for p in plan]
        check(f"{branch}: trial_id tu 1..256 lien tuc",
              ids == list(range(1, 257)))
        # xac nhan phu thuoc thu tu: doi thu tu HP -> doi thu to hop
        p0 = build_grid_plan(b, BRANCH_HP[branch])
        p1 = build_grid_plan(b, list(reversed(BRANCH_HP[branch])))
        same = ({tuple(x[h] for h in BRANCH_HP[branch]) for x in p0} ==
                {tuple(x[h] for h in BRANCH_HP[branch]) for x in p1})
        check(f"{branch}: tap to hop doc lap thu tu HP", same)

    print()
    print("=" * 70)
    print("3) Random mode van hoat dong (fallback)")
    print("=" * 70)
    b = space["face"]
    r1 = build_trial_plan(b, BRANCH_HP["face"], 8, seed=42, search="random")
    r2 = build_trial_plan(b, BRANCH_HP["face"], 8, seed=42, search="random")
    check("random: 8 trial", len(r1) == 8)
    check("random: reproducible voi seed", r1 == r2)
    g = build_trial_plan(b, BRANCH_HP["face"], 0, search="grid")
    check("grid qua build_trial_plan: 256", len(g) == 256, f"-> {len(g)}")
    g8 = build_trial_plan(b, BRANCH_HP["face"], 8, search="grid")
    check("grid gioi han 8 trial", len(g8) == 8, f"-> {len(g8)}")

    print()
    print("=" * 70)
    print("4) CLI co --search")
    print("=" * 70)
    import subprocess
    r = subprocess.run([sys.executable, "-m", "src.training.tuner", "--help"],
                       capture_output=True, text=True, cwd=str(REPO),
                       encoding="utf-8", errors="replace")
    h = (r.stdout or "") + (r.stderr or "")
    check("--search co trong --help", "--search" in h)
    check("mô tả --epochs nói 15", "15" in h and "epoch" in h.lower())

    # giá trị mặc định thật của argparse
    from src.training.tuner import build_parser
    ap = build_parser()
    args = ap.parse_args(["--branch", "face", "--train-csv", "a",
                           "--val-csv", "b"])
    check("--epochs default = 15", args.epochs == 15, f"-> {args.epochs}")
    check("--search default = grid", args.search == "grid",
          f"-> {args.search}")
    check("--trials default = 30", args.trials == 30, f"-> {args.trials}")

    print()
    print("=" * 70)
    print(f"KET QUA: OK={OK}  FAIL={FAIL}")
    print("=" * 70)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
