# Demo — Chạy 1 lệnh Emotion Fusion

> Biến checkpoint tốt nhất thành demo chạy được ngay, sinh JSON + `index.html` rút gọn.

## Trạng thái: ĐÃ LÀM

| File | Nội dung |
|---|---|
| `src/demo/__main__.py` | CLI 1 lệnh — nạp checkpoint, suy `num_classes` từ shape, dự đoán, ghi `result.json` + `index.html` |
| `src/demo/emotion_predictor.py` | Bọc model cho app realtime (kế thừa từ script gốc `emotion_predictor.py`) |
| `src/demo/realtime_app.py` | App realtime camera + micro (kế thừa từ `app_realtime_fusion.py`) |
| `src/data/make_demo.py` | Sinh bộ mẫu demo vào `data/processed/demo/` |

> Test: `tests/unit/test_visualize_and_demo.py` — 20 case cho tiền xử lý, schema JSON và CLI demo.

## 1. Mục tiêu
- Fresh clone + 1 lệnh là chạy được, không cần mở notebook.
- Input mẫu nhẹ dưới 5 MB trong `data/processed/demo/`.
- Đo latency live, output đúng schema API đã chốt.

## 2. Input mẫu
```
data/processed/demo/
├── face_01_label0.png    # ảnh xám 48x48 mẫu
├── face_02_label0.png
├── face_03_label2.png
├── voice_01_label6.wav   # WAV 16 kHz mono mẫu 3–5 giây
├── voice_02_label6.wav
└── voice_03_label6.wav
```

Tiền xử lý demo: ảnh resize 48x48 grayscale, normalize theo mean/std **của checkpoint**; audio resample 16 kHz mono, pad/cắt 4 giây, mel 128×128, chuẩn hóa theo mean/std của checkpoint.

> ⚠️ Mean/std lấy từ checkpoint (`mean`/`std` trong `best.pt`), **không** dùng 0,5 cố định — checkpoint đã train với giá trị riêng (mặt `0,4597/0,2667`, tiếng `-58,3231/21,0296`).

## 3. Lệnh chạy
```bash
# Cả 2 nhánh + fusion (đầy đủ)
python -m src.demo \
  --image data/processed/demo/face_01_label0.png \
  --audio data/processed/demo/voice_01_label6.wav \
  --face-ckpt results/runs/20261202-055803/best.pt \
  --audio-ckpt results/runs/20261117-063812/best.pt \
  --w-face 0.5 --w-audio 0.5

# Chỉ nhánh mặt
python -m src.demo \
  --image data/processed/demo/face_01_label0.png \
  --face-ckpt results/runs/20261202-055803/best.pt --no-audio

# Chỉ nhánh tiếng
python -m src.demo \
  --audio data/processed/demo/voice_01_label6.wav \
  --audio-ckpt results/runs/20261117-063812/best.pt --no-face
```

### Tham số CLI

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--image` | — | Đường dẫn ảnh khuôn mặt (48×48 grayscale) |
| `--audio` | — | Đường dẫn âm thanh (`.wav` hoặc `.npy` mel 128×128) |
| `--face-ckpt` | — | Checkpoint nhánh mặt (`best.pt`) |
| `--audio-ckpt` | — | Checkpoint nhánh tiếng (`best.pt`) |
| `--w-face` | `0.5` | Trọng số nhánh mặt trong late fusion |
| `--w-audio` | `None` (= `1 − w_face`) | Trọng số nhánh tiếng |
| `--method` | `geometric` | `geometric` \| `arithmetic` |
| `--out-dir` | `results/demo/<ts>` | Thư mục ghi kết quả |
| `--device` | `auto` | `auto` \| `cpu` \| `cuda` \| `mps` |
| `--no-face` / `--no-audio` | — | Chạy chỉ 1 modality |

## 4. Output
```
results/demo/<ts>/
├── result.json   # emotion, confidence, probs_fused[7], inference_time_ms, ...
└── index.html    # bản rút gọn của report.html, mở bằng double-click
```

Ví dụ `result.json` (rút gọn — file thật có thêm `probs_face`, `probs_audio`, `num_classes`, `class_names`, `method`, `w_face`, `w_audio`, `device`, `timestamp`):
```json
{
  "emotion": "surprise",
  "emotion_vi": "Ngạc nhiên",
  "confidence": 0.3636,
  "probs_fused": [0.0916, 0.0612, 0.0441, 0.0809, 0.0569, 0.3636, 0.3017],
  "inference_time_ms": 0.234,
  "num_classes": 7
}
```

> `probs_fused` đủ **7 phần tử**, tổng = 1.

## 5. Yêu cầu kỹ thuật (đã hiện thực)
- **Suy `num_classes` từ shape checkpoint** thay vì hardcode — đọc `backbone.fc.1.weight` (mặt) và `head.5.weight` (tiếng). Nhờ vậy tương thích mọi checkpoint bất kể số lớp, không crash `load_state_dict`.
- Label lấy từ `DANH_SACH_CAM_XUC_EN` trong `src/data/labels.py` (7 phần tử, cùng thứ tự với cả 2 nhánh).
- Có `--w-face` / `--w-audio` để chỉnh trọng số fusion khi demo.
- Có `--no-face` / `--no-audio` cho trường hợp chỉ có 1 modality.
- `index.html` sinh bằng `visualize_html.build_demo_page()` — offline 100%.

## 6. Checklist nghiệm thu
- [x] Chạy được sau `pip install -r requirements.txt` (đã kiểm chứng trên CPU).
- [x] Output JSON đủ 4 trường, `probs_fused` tổng bằng 1 và **đủ 7 phần tử**.
- [x] `index.html` mở offline được, hiện đúng emotion và latency.
- [x] Suy `num_classes` tự động từ checkpoint (không hardcode).
- [ ] Latency end-to-end ≤ 200 ms **trên GPU lab** — hiện mới đo trên CPU.

> **Kết quả kiểm chứng 2026-12-04 (CPU):** `inference_time_ms ≈ 0,23 ms` cho phần suy luận model; tổng thời gian CLI (bao gồm nạp checkpoint + tính mel) ≈ 0,5 s.

## 7. App realtime (camera + micro)

```bash
bash scripts/run_realtime.sh          # Linux/Mac
# Windows: python -m src.demo.realtime_app
```

App realtime dùng `src/demo/emotion_predictor.py`, hỗ trợ 2 backend phát hiện mặt: YuNet (ONNX) và Haar cascade (fallback).
