# `scripts/oneoff/` — script dùng một lần (lưu trữ lịch sử)

Thư mục này chứa các script **đã hoàn thành nhiệm vụ một lần** trong quá trình xây dựng
dữ liệu / cân bằng split / vẽ báo cáo EDA. Chúng **không** nằm trong luồng chạy hiện tại
của project (`train → eval → visualize → demo`), nhưng được **giữ lại** để minh bạch
học thuật và để tái lập số liệu đã báo cáo trong Word/Slide.

## Vì sao tách ra khỏi `scripts/`

`scripts/` chỉ nên chứa script **còn dùng được ngay**: kiểm tra dữ liệu, train/eval,
export ONNX, sinh log, kiểm thử Colab. Các script ở đây là bước trung gian lịch sử
(phân tích khả thi, MILP/CP-SAT cân bằng speaker, dọn dữ liệu thô...) → gom vào
`oneoff/` để người mới đọc repo không nhầm là entrypoint.

## Danh sách

| Nhóm | Script | Việc đã làm |
|---|---|---|
| Phân tích khả thi | `analyze_feasibility.py`, `analyze_speaker_limits.py`, `check_subset_feasibility.py`, `check_face_optimum.py`, `check_remaining_sources.py`, `check_class_dist.py` | Trả lời "có đủ dữ liệu/đủ speaker cho mục tiêu N mẫu/lớp không" trước khi build bộ 10k |
| Tải dữ liệu | `download_mead.py` | Tải EmoFI-MEAD từ HuggingFace (~22,4 GB) — nguồn **không** đi vào checkpoint cuối |
| Fine-tune tiếng Việt | `merge_datviet_7c.py` | Gộp bộ audio 7 lớp gốc với DataViet (4 lớp → chiếu về 7 lớp) để fine-tune tiếng Việt. Config đi kèm (`configs/audio_datviet*.yaml`) **đã xoá** ở module 19 — script giữ lại làm tham chiếu lịch sử |
| Cân bằng split | `milp_rebalance.py`, `cpsat_rebalance.py`, `apply_rebalance.py`, `refine_rebalance.py`, `refine_disgust.py`, `verify_rebalance.py` | Tối ưu phân công speaker vào val/test sao cho 2 tập cùng phân bố lớp mà không rò rỉ speaker |
| Kiểm tra dữ liệu | `audit_hq.py`, `check_min_leak.py`, `check_files_exist.py`, `check_workers.py`, `du_data.py`, `cleanup_data.py`, `check_report.py`, `check_balance.py`, `check_splits.py` | Audit bộ HQ, kiểm tra leakage tối thiểu, dung lượng, dọn file rác |
| Vẽ EDA | `viz_common.py`, `viz_plots.py`, `viz_report.py`, `viz_add_compare.py` | Sinh `results/eda/*.png` + `results/eda/report.html` (5,1 MB, offline) |
| Xác minh cuối | `verify_final.py` | Kiểm tra chéo toàn bộ số liệu báo cáo EDA |

> `results/eda/report.html` trong repo chính là artifact do nhóm script `viz_*.py` sinh ra.
> Báo cáo đó mô tả bộ dữ liệu thang **10 lớp** thời điểm đó — xem ghi chú lịch sử ở `docs/eda.md`.

## Cách chạy lại

Các script này dùng **đường dẫn tương đối theo gốc repo** (`data/splits/...`, `results/eda/...`),
nên phải chạy **từ gốc repo**:

```bash
python scripts/oneoff/viz_plots.py     # sinh biểu đồ EDA
python scripts/oneoff/viz_report.py    # render results/eda/report.html
```

Riêng `viz_report.py` import `viz_common` theo kiểu module phẳng → chạy trong thư mục này:

```bash
cd scripts/oneoff && python viz_report.py && cd ../..
```

Cần dữ liệu `data/splits/{face_hq,audio_wav_hq}_{train,val,test}.csv` (bộ HQ) — nếu máy
chưa có thì phải dựng lại bộ dữ liệu trước (`python -m src.data.make_hq_splits`).
