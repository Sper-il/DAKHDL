# Đề bài môn học (nguyên văn)

> Giữ nguyên câu chữ đề bài để đối chiếu phạm vi đồ án với yêu cầu của giảng viên.
> Nguồn: file `đề.txt` ở gốc repo (đã chuyển vào `docs/` ngày 2026-12-12).

## Đề tài

**Nghiên cứu và xây dựng hệ thống nhận diện cảm xúc con người dựa trên biểu cảm khuôn mặt và tín hiệu âm thanh sử dụng Deep Learning.**

## Đối chiếu với sản phẩm hiện tại

| Yêu cầu trong đề | Đáp ứng trong repo | Nơi kiểm chứng |
|---|---|---|
| Nhận diện cảm xúc từ **biểu cảm khuôn mặt** | `FaceCNN` (ResNet-18 1 kênh, ảnh xám 96×96), test acc **0,7121** / macro-F1 **0,7140** | `docs/models.md`, `results/runs/20261202-055803/` |
| Nhận diện cảm xúc từ **tín hiệu âm thanh** | `AudioCNN` (VGG-style 4 khối trên Mel 128×128), test acc **0,6480** / macro-F1 **0,6411** | `docs/models.md`, `results/runs/20261117-063812/` |
| Dùng **Deep Learning** | PyTorch 2.x, transfer learning ResNet-18 + CNN tự thiết kế, AMP, SpecAugment, early stopping | `src/models/`, `src/training/` |
| **Kết hợp hai modality** | Late fusion `geometric` với `w_face = 0,5`; fusion acc **0,8292 ± 0,0047** / macro-F1 **0,8258 ± 0,0046** | `docs/evaluation.md`, `src/models/fusion.py` |
| **Nghiên cứu** (phân tích, so sánh) | Module Log (24 mục), Decisions Log (D-01 → D-25), so sánh Lần train 1 vs 2, chẩn đoán domain shift, ablation trọng số `w_face` 20 seeds | `docs/progress_status.md`, `docs/decisions.md`, `MODEL_WORKFLOW.md` |
