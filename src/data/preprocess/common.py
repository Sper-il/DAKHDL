"""Tiện ích dùng chung cho pipeline tiền xử lý (đọc manifest, ghi index/báo cáo).

Manifest chia tập ở results/eda/splits/ (mục 3.6) là nguồn khóa duy nhất:
mỗi file thô thuộc đúng một split (train/validation/test), không chia lại.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..common import RAW
from .config import LABEL_TO_INDEX, manifest_path


def read_manifest(dataset: str, splits_dir: Path, limit: int | None = None) -> list[dict[str, str]]:
    path = manifest_path(dataset, splits_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu manifest {path}. Hãy chạy EDA mục 3 trước: python -m src.data.eda.run_eda"
        )
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    return rows


def raw_path(dataset: str, rel: str) -> Path:
    return RAW / dataset / rel


def write_index(out_path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def summarize(rows: list[dict[str, Any]], ok_key: str = "status") -> dict[str, Any]:
    by_split: dict[str, Any] = {}
    for split in sorted({r["split"] for r in rows}):
        sub = [r for r in rows if r["split"] == split]
        by_split[split] = {
            "total": len(sub),
            "ok": sum(1 for r in sub if r.get(ok_key) == "ok"),
            "errors": sum(1 for r in sub if r.get(ok_key) != "ok"),
            "by_label": dict(Counter(r["label"] for r in sub)),
        }
    return {
        "total": len(rows),
        "ok": sum(1 for r in rows if r.get(ok_key) == "ok"),
        "by_split": by_split,
    }


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def label_index(label: str) -> int:
    return LABEL_TO_INDEX.get(label, -1)
