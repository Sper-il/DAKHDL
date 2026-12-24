"""Gộp PROMPTING_LOG của repo (main) với bản trong Downloads.

Nguyên tắc:
- Giữ nguyên mã P-001..P-054 và nội dung của bản repo (main) — nhiều tài liệu
  đang trích dẫn các mã này (P-045..P-054...).
- Các phiên chỉ có trong bản Downloads (không trùng thời gian với repo)
  được bổ sung thành P-055..P-089, giữ nguyên nội dung gốc.
- Với 3 phiên trùng thời gian nhưng bản Downloads có prompt chi tiết/dài hơn
  đáng kể, thay prompt bằng bản chi tiết và ghi chúrõ trong cột vấn đề.
- Xuất lại CSV chuẩn (UTF-8, không BOM) và Markdown trình bày đẹp, khớp 1-1.
Chạy: python scripts/oneoff/gop_prompting_merge.py
"""
import csv
from pathlib import Path

REPO_CSV = Path('E:/DAKHDL/PROMPTING_LOG.csv')
DL_CSV = Path('C:/Users/Admin/Downloads/PROMPTING_LOG.csv')
OUT_CSV = Path('E:/DAKHDL/PROMPTING_LOG.csv')
OUT_MD = Path('E:/DAKHDL/PROMPTING_LOG.md')
FIELDS = ['Mã', 'Thời gian', 'Công cụ', 'Trạng thái', 'Mục tiêu', 'Prompt',
          'Kết quả', 'File thay đổi', 'Cách kiểm chứng', 'Vấn đề / chỉnh sửa tay']


def load(p):
    with open(p, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        clean = {}
        for k, v in row.items():
            if k is None:
                continue
            clean[k.lstrip('\ufeff').strip().strip('"')] = (v or '').strip()
        out.append(clean)
    return out


repo = load(REPO_CSV)
dl = load(DL_CSV)

merged = [dict(r) for r in repo]
repo_by_time = {r['Thời gian']: r for r in merged}
enriched = []
for r in dl:
    t = r.get('Thời gian', '')
    if t in repo_by_time:
        base = repo_by_time[t]
        # Làm giàu prompt nếu bản Downloads dài hơn rõ rệt
        if len(r.get('Prompt', '')) > len(base.get('Prompt', '')) * 1.3:
            base['Prompt'] = r['Prompt']
            note = 'Prompt được thay bằng bản chi tiết hơn từ bản Downloads (cùng phiên, trùng thời gian).'
            cur = base.get('Vấn đề / chỉnh sửa tay', '').strip()
            if note not in cur:
                base['Vấn đề / chỉnh sửa tay'] = (cur + ' ' + note).strip() if cur and cur != 'không' else note
            enriched.append(base['Mã'])
    else:
        merged.append(dict(r))

dl_only = [r for r in merged[len(repo):]]
dl_only.sort(key=lambda r: r.get('Thời gian', ''))
start = max(int(r['Mã'].split('-')[1]) for r in repo) + 1
for i, r in enumerate(dl_only):
    r['Mã'] = f'P-{start + i:03d}'

merged.sort(key=lambda r: int(r['Mã'].split('-')[1]))
print('repo:', len(repo), 'dl:', len(dl), 'dl_only:', len(dl_only),
      'merged:', len(merged), 'enriched:', enriched)
print('new codes:', [r['Mã'] for r in dl_only][:3], '...', [r['Mã'] for r in dl_only][-3:])

# --- Ghi CSV ---
with open(OUT_CSV, 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in merged:
        w.writerow({k: r.get(k, '') for k in FIELDS})

# --- Ghi Markdown ---
ok = sum(1 for r in merged if r.get('Trạng thái') == 'OK')
partial = sum(1 for r in merged if r.get('Trạng thái') == 'PARTIAL')
fail = sum(1 for r in merged if r.get('Trạng thái') == 'FAIL')
other = [r['Mã'] for r in merged if r.get('Trạng thái') not in ('OK', 'PARTIAL', 'FAIL')]


def fence(text):
    text = (text or '').replace('```', '```\u200b')
    return '```text\n' + text + '\n```'


lines = []
lines.append('# 📝 PROMPTING_LOG — Nhật ký Prompt')
lines.append('')
lines.append('> **Ghi chú (2026-12-04):** File này là **nhật ký lịch sử** các phiên làm việc — giữ nguyên nội dung để phục vụ minh bạch học thuật.')
lines.append('> Trạng thái thiết kế **hiện tại** của project nằm ở `docs/progress_status.md` (single source of truth), tài liệu kỹ thuật ở `docs/`.')
lines.append('> ⚠️ Các mục `P-0xx` ghi nhận trạng thái **tại thời điểm đó** (một số mục mô tả thang 10 lớp đã bị bỏ — xem `docs/decisions.md`).')
lines.append('')
lines.append('> **Gộp bản (2026-12-24):** Đã pull `origin/main` (mới nhất) rồi gộp với bản `PROMPTING_LOG` trong thư mục Downloads. '
             'Mã `P-001` → `P-054` giữ nguyên theo bản `main` để không phá các trích dẫn trong tài liệu; '
             'các phiên chỉ có trong bản Downloads được bổ sung thành `P-055` → `P-089` (xếp theo thời gian phát sinh). '
             'File CSV đi kèm (`PROMPTING_LOG.csv`) tương ứng 1-1 với file này.')
lines.append('')
lines.append('---')
lines.append('')
for r in merged:
    lines.append(f"### {r['Mã']} | {r.get('Thời gian','')} | {r.get('Công cụ','')} | {r.get('Trạng thái','')}")
    lines.append(f"- **Mục tiêu:** {r.get('Mục tiêu','')}")
    lines.append('- **Prompt:**')
    lines.append('  ' + fence(r.get('Prompt', '')).replace('\n', '\n  '))
    lines.append(f"- **Kết quả:** {r.get('Kết quả','')}")
    lines.append(f"- **File thay đổi:** {r.get('File thay đổi','')}")
    lines.append(f"- **Cách kiểm chứng:** {r.get('Cách kiểm chứng','')}")
    lines.append(f"- **Vấn đề / chỉnh sửa tay:** {r.get('Vấn đề / chỉnh sửa tay','') or 'không'}")
    lines.append('')
lines.append('---')
lines.append('')
lines.append('## 📊 Tổng quan nhanh')
lines.append('')
lines.append('| Nhóm | Mã | Trạng thái |')
lines.append('|---|---|---|')
lines.append(f"| Nền tảng của bản `main` (giữ nguyên mã) | `P-001` → `P-054` | Xem từng mục |")
lines.append(f"| Bổ sung từ bản Downloads (2026-12-24) | `P-055` → `P-{start + len(dl_only) - 1:03d}` | Xem từng mục |")
lines.append('')
lines.append(f"> Tổng: **{len(merged)}** mục · OK: **{ok}** · PARTIAL: **{partial}** · FAIL: **{fail}**"
             + (f" · Khác: {', '.join(other)}" if other else ''))
lines.append('')
OUT_MD.write_text('\n'.join(lines), encoding='utf-8')
print('Wrote', OUT_CSV, 'and', OUT_MD)
