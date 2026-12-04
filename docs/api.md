# API nội bộ giữa các module

> Thang cảm xúc chuẩn: **7 lớp** (angry, disgust, fear, happy, sad, surprise, neutral).

## FaceDataset
- Input: `face_01.png` (xám 48x48) + label 0–6.
- Output: `{'image': tensor [1,48,48], 'label': int}`.

## AudioDataset
- Input: `voice_01.wav` (16 kHz mono ~4 giây) + label 0–6.
- Output: `{'mel': tensor [1,128,128], 'label': int}`.
- Nguồn nhanh: `data/splits/audio_*_proc.csv` (cột `mel_path`) để đọc mel `.npy` có sẵn, không cần librosa lúc train.

## FaceCNN / AudioCNN
- Input: batch `[B,1,48,48]` (mặt) hoặc `[B,1,128,128]` (tiếng).
- Output: `probs_face [B,7]` sau softmax; `probs_audio [B,7]` sau softmax.
- Mã nguồn: `src/models/architectures.py`, dựng qua `src/models/architecture.py::build_model(kind, num_classes)`.
- **Chỉ 2 model**: FaceCNN (ResNet-18 1 kênh) và AudioCNN (VGG-style 4 khối). Không có nhánh phụ `part_head` / `tone_head`.

## fuse_probs
- Input: `p_face [7] hoặc [B,7]`, `p_audio [7] hoặc [B,7]`, `w_face=0,5, w_audio=0,5`, `method='geometric'`.
- Xử lý: `_align_probs` cắt về `min` số lớp của 2 phân bố (cả 2 đều 7 nên giữ nguyên 7; fallback về số lớp nhỏ hơn cho checkpoint cũ) rồi chuẩn hoá lại tổng bằng 1.
- Output: `p_fused [7]`.
- Công thức:
  - `arithmetic`: `p_fused = w_face * p_face_norm + w_audio * p_audio_norm`
  - `geometric`: `p_fused ∝ p_face^w_face * p_audio^w_audio` (Product of Experts trên miền log)
- **Method hợp lệ: `arithmetic` | `geometric`** (không có `weighted_average` — giá trị đó sẽ raise `ValueError`).
- Hỗ trợ **cả NumPy lẫn PyTorch** — tự phát hiện kiểu input: NumPy dùng cho vòng eval, Torch dùng cho forward lúc train.

## predict_fused
- Input: `p_face`, `p_audio`, `w_face`, `w_audio`, `method`.
- Output: `{'emotion': str, 'confidence': float}` (+ `probs` khi input có batch).

## metrics.evaluate_branch
- Input: `model`, `loader`, `device`, `num_classes`, `use_amp`.
- Output: `accuracy`, `f1_macro`, `confusion_matrix` (list NxN), `inference_time_ms`, `latency_p50_ms`, `latency_p95_ms`, `per_class`, `top2_accuracy`, `loss`, `n`.

## metrics.evaluate_fusion
- Input: `face_model`, `audio_model`, `loader_pairs` (yield `(x_face, x_audio, y_f, y_a)`), `w_face`, `w_audio`, `device`, `num_classes`, `method`.
- Ràng buộc: nhãn 2 nhánh phải khớp từng cặp (`assert yf == ya`).
- Output: `accuracy`, `f1_macro`, `confusion_matrix`, `inference_time_ms`, `w_face`, `w_audio`, `e2e_latency_ms`, `method`.

## visualize_html.build_report — ✅ đã triển khai
- Input: `run_dir` (chứa `metrics.json` hoặc `results.json` + `plots/*.png` + `config.yaml`), `template_path` (mặc định template của skill), `out_path`, `project`, `metrics`.
- Output: `report.html` offline duy nhất, số khớp `metrics.json`.
- Template: `.cursor/skills/ai-fusion-workflow/templates/report.html` — 9 mục, ảnh nhúng base64, không URL ngoài.

## visualize_html.build_demo_page — ✅ đã triển khai
- Input: `result` (dict từ `src/demo/__main__.py`), `out_path`, `image_path`, `title`.
- Output: `index.html` offline duy nhất (bản rút gọn của `report.html`).

## demo CLI — ✅ đã triển khai
- Lệnh: `python -m src.demo --image <png> --audio <wav> --face-ckpt <pt> --audio-ckpt <pt>` (+ `--w-face`, `--w-audio`, `--method`, `--out-dir`, `--device`, `--no-face`, `--no-audio`).
- Output: `results/demo/<ts>/result.json` + `index.html`.
- Schema `result.json`: `emotion`, `emotion_vi`, `confidence`, `probs_face`, `probs_audio`, `probs_fused`, `inference_time_ms`, `num_classes`, `class_names`, `method`, `w_face`, `w_audio`, `device`, `timestamp`.
- Yêu cầu kỹ thuật: suy `num_classes` tự động từ shape checkpoint (`backbone.fc.1.weight` cho mặt, `head.5.weight` cho tiếng) để tương thích mọi checkpoint bất kể số lớp.
