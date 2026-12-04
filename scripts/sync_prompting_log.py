#!/usr/bin/env python
"""Sinh lại PROMPTING_LOG.csv từ PROMPTING_LOG.md — giữ 2 file luôn khớp 1-1.

Format CSV: 10 cột
  Mã, Thời gian, Công cụ, Trạng thái, Mục tiêu, Prompt, Kết quả,
  File thay đổi, Cách kiểm chứng, Vấn đề / chỉnh sửa tay

Cách dùng:
    python scripts/sync_prompting_log.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

THU_MUC_GOC = Path(__file__).resolve().parents[1]
FILE_MD = THU_MUC_GOC / "PROMPTING_LOG.md"
FILE_CSV = THU_MUC_GOC / "PROMPTING_LOG.csv"

# `### P-001 | 2026-10-29 08:46 | Antigravity | OK`
RE_TIEU_DE = re.compile(r"^### (P-\d+) \| ([^|]+?) \| ([^|]+?) \| ([^|]+?)\s*$")


def _chuan_hoa(text: str) -> str:
    """Gộp các dòng vô nghĩa thành 1 dòng, bỏ ký tự thừa."""
    return " ".join(text.split()).strip()


def doc_muc():
    """Đọc PROMPTING_LOG.md và trả về danh sách mục (dict)."""
    noi_dung = FILE_MD.read_text(encoding="utf-8")
    dong = noi_dung.splitlines()

    muc = []
    i = 0
    while i < len(dong):
        khop = RE_TIEU_DE.match(dong[i].strip())
        if not khop:
            i += 1
            continue

        ma, thoi_gian, cong_cu, trang_thai = (x.strip() for x in khop.groups())
        i += 1

        truong = {}
        while i < len(dong) and not dong[i].startswith("### "):
            dong_i = dong[i]
            if dong_i.startswith("- **"):
                # `- **Tên:** giá trị`
                mo = re.match(r"^- \*\*(.+?):\*\*\s*(.*)$", dong_i)
                if mo:
                    ten = mo.group(1).strip()
                    gia_tri = [mo.group(2).strip()]
                    i += 1
                    # Gom các dòng tiếp theo (kể cả dòng trong code block) cho tới khi gặp trường khác
                    while i < len(dong):
                        dong_j = dong[i]
                        if re.match(r"^- \*\*.+?:\*\*", dong_j) or dong_j.startswith("### "):
                            break
                        if dong_j.strip().startswith("```"):
                            # Bỏ khối code, chỉ giữ nội dung trong ngoặc text
                            i += 1
                            trong_code = []
                            while i < len(dong) and not dong[i].strip().startswith("```"):
                                trong_code.append(dong[i])
                                i += 1
                            i += 1
                            gia_tri.append(" ".join(trong_code))
                            continue
                        gia_tri.append(dong_j.strip())
                        i += 1
                    truong[ten] = _chuan_hoa(" ".join(g for g in gia_tri if g))
                else:
                    i += 1
            else:
                i += 1

        muc.append({
            "Mã": ma,
            "Thời gian": thoi_gian,
            "Công cụ": cong_cu,
            "Trạng thái": trang_thai,
            "Mục tiêu": truong.get("Mục tiêu", ""),
            "Prompt": truong.get("Prompt", ""),
            "Kết quả": truong.get("Kết quả", ""),
            "File thay đổi": truong.get("File thay đổi", ""),
            "Cách kiểm chứng": truong.get("Cách kiểm chứng", ""),
            "Vấn đề / chỉnh sửa tay": truong.get("Vấn đề / chỉnh sửa tay", ""),
        })
    return muc


def ghi_csv(muc):
    with open(FILE_CSV, "w", newline="", encoding="utf-8") as tep:
        bo_ghi = csv.writer(tep, quoting=csv.QUOTE_ALL, lineterminator="\n")
        bo_ghi.writerow([
            "Mã", "Thời gian", "Công cụ", "Trạng thái", "Mục tiêu", "Prompt",
            "Kết quả", "File thay đổi", "Cách kiểm chứng", "Vấn đề / chỉnh sửa tay",
        ])
        for m in muc:
            bo_ghi.writerow([
                m["Mã"], m["Thời gian"], m["Công cụ"], m["Trạng thái"], m["Mục tiêu"],
                m["Prompt"], m["Kết quả"], m["File thay đổi"], m["Cách kiểm chứng"],
                m["Vấn đề / chỉnh sửa tay"],
            ])


if __name__ == "__main__":
    ds = doc_muc()
    ghi_csv(ds)
    print(f"[sync] Đã ghi {len(ds)} mục vào {FILE_CSV.name}")
