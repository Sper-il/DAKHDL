# Visualization — Trực quan hóa bằng report.html offline

> Chuẩn render báo cáo một file HTML duy nhất, mở bằng double-click, không cần mạng.

## Trạng thái: ĐÃ LÀM

| File | Nội dung |
|---|---|
| `src/evaluation/visualize.py` | `plot_confusion_matrix()`, `plot_loss_curve()`, `plot_per_class_f1()`, `plot_weight_curve()`, `render_all_plots()` — matplotlib (backend `Agg`), xuất PNG |
| `src/evaluation/visualize_html.py` | `_img_b64()`, `metrics_table()`, `build_report()`, `build_demo_page()` — render 1 file HTML offline |

> Test: `tests/unit/test_visualize_and_demo.py` — 20 case cho hàm vẽ, nhúng base64, dựng report và CLI demo.

## 1. Nguyên tắc
- Một lần chạy chỉ sinh một `report.html` duy nhất trong `results/runs/<ts>/`.
- Offline 100%: không CDN, không font ngoài, ảnh nhúng base64, CSS inline.
- Số trong HTML phải khớp `metrics.json` (ưu tiên) hoặc `results.json` (fallback), không sửa tay.
- Dung lượng mục tiêu dưới 10 MB để nộp bài và chấm offline.

## 2. Luồng render
```
metrics.json (hoặc results.json) + plots/*.png + config.yaml
  → src/evaluation/visualize.py::render_all_plots(run_dir, metrics)
  → results/runs/<ts>/plots/*.png
  → src/evaluation/visualize_html.py::build_report(run_dir)
  → results/runs/<ts>/report.html
```

Khung HTML: `.cursor/skills/ai-fusion-workflow/templates/report.html`.

Hàm chính:
- `_img_b64(path, max_side=800, quality=80)`: resize cạnh dài về 800, nén JPEG quality 80, nhúng base64.
- `metrics_table(metrics)`: bảng nhánh, target, accuracy, F1, kết luận ĐẠT/CHƯA ĐẠT.
- `build_report(run_dir, template_path=None, out_path=None, project=None, metrics=None)`: đọc JSON, thay placeholder `PROJECT, RUN_ID, COMMIT, TIME, CHECKPOINT, METRICS_TABLE, LOSS_CURVE_IMG, DATA_DIST_IMG, TRAIN_SAMPLES, CONFUSION_IMGS, GOOD_SAMPLES, BAD_CASES, E2E_LATENCY_MS, THROUGHPUT_RPS, VRAM_MB, WEIGHT_CURVE_IMG, LIMITATIONS, NEXT_STEPS`, ghi `report.html`.
- `build_demo_page(result, out_path, image_path=None, title="Demo")`: sinh `index.html` rút gọn cho demo 1 lệnh.

## 3. Nội dung bắt buộc trong report.html
Template có sẵn **9 mục** phủ đủ 6 nhóm nội dung bắt buộc:

| # | Mục trong template | Nhóm yêu cầu |
|---|---|---|
| 2 | Bảng metric pass/fail theo `configs/eval_config.yaml` | ① Metric pass/fail |
| 3 | Đồ thị loss train/val (`loss_curve.png`) | ② Đồ thị loss |
| 5 | Confusion matrix 3 nhánh (`$CONFUSION_IMGS`) | ③ Confusion matrix |
| 6 | Mẫu tốt (`$GOOD_SAMPLES`) + mục 7 = 5 case tệ nhất (`$BAD_CASES`) | ④ Mẫu tốt + case tệ |
| 8 | Latency end-to-end, throughput, VRAM | ⑤ Latency / throughput / VRAM |
| 9 | Limitations + Next steps cụ thể | ⑥ Limitations + next steps |

Ngoài ra mục 4 hiển thị phân bố dữ liệu và mục 8 hiển thị đường cong trọng số fusion (`$WEIGHT_CURVE_IMG`).

## 4. Lệnh chạy
```bash
# Sinh PNG + report.html cho 1 run
python -m src.evaluation.visualize --run-dir results/runs/<ts>

# Chỉ sinh PNG, không render HTML
python -m src.evaluation.visualize --run-dir results/runs/<ts> --no-html

# Mở báo cáo
start results/runs/<ts>/report.html
```

> `python -m src.evaluation` cũng gọi `build_report` tự động sau khi eval xong — không cần chạy lệnh riêng.

## 5. Xử lý sự cố
- Thiếu ảnh: placeholder hiện "Chưa có ảnh mẫu", cần chạy `visualize.py` để sinh plots trước.
- File quá nặng: giảm `max_side`, giảm quality JPEG, giới hạn số ảnh mẫu còn 6.
- Số lệch giữa HTML và JSON: luôn render lại từ `build_report`, không sửa HTML tay.

## 6. Kết quả kiểm chứng (2026-12-04)

```bash
python -m src.evaluation.visualize --run-dir results/runs/<ts>
```
- Sinh 8 PNG vào `results/runs/<ts>/plots/`.
- `report.html` ≈ **256 KB**, chứa **6 ảnh base64**, **0 placeholder sót**, **0 URL ngoài** → mở offline 100%.
- Dung lượng nằm dưới ngưỡng 10 MB.

> Lưu ý: `results/eda/report.html` (báo cáo EDA, ~5,1 MB) là file **khác**, do nhóm script EDA sinh ra (`notebooks/2026-11-03_eda_html.py` + `scripts/oneoff/viz_report.py`) — artifact vẫn được giữ lại, xem `docs/eda.md` mục 4.

## 7. Sơ đồ luồng xử lý dữ liệu (docs/figures/)

Hình mô tả pipeline dữ liệu **đúng theo code**, dùng để chèn vào báo cáo / slide thuyết trình.

| File | Nội dung |
|---|---|
| `docs/figures/data_pipeline_audio.png` | Luồng nhánh tiếng: WAV → chuẩn hoá 16 kHz/4 s → log-Mel 2048 → cache `.npy` → split seed 42 (theo speaker) → SpecAugment + z-score per-sample → Audio CNN 4 khối → Softmax 7 lớp |
| `docs/figures/data_pipeline_face.png` | Luồng nhánh mặt: FER2013 → ảnh xám 48×48 + Normalize → augment train → split → ResNet-18 1 kênh (nội suy 96×96) → Softmax 7 lớp |
| `docs/figures/data_pipeline_audio.html` | Bản HTML của luồng tiếng kèm bảng đối chiếu từng bước với file code |

### Sinh lại hình

```bash
python -m src.evaluation.plot_pipeline --branch both        # cả 2 nhánh
python -m src.evaluation.plot_pipeline --branch audio       # chỉ nhánh tiếng
python -m src.evaluation.plot_pipeline --branch face --dpi 300   # xuất cao hơn
```

Source: `src/evaluation/plot_pipeline.py` (matplotlib, backend `Agg`).

### Điểm cần nêu khi trình bày

1. **z-score là per-sample**, không dùng mean/std toàn tập → có rò rỉ thống kê rất nhẹ giữa train và test. Không ghi "chuẩn hoá toàn tập" trong báo cáo.
2. **SpecAugment chỉ áp dụng cho train**; val/test dùng mel sạch đã chuẩn hoá.
3. **Split âm thanh theo speaker** (không theo mẫu) → không rò rỉ giọng nói giữa các tập.
4. Tham số mel cố ý giữ `n_fft=2048` để khớp checkpoint (xem `docs/decisions.md` D-19).

