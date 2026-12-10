/**
 * Cấu hình runtime của model đang chạy trên web.
 *
 * ⚠️ KHÔNG hardcode ở nhiều nơi. Giá trị dưới đây được sinh tự động bởi
 * `scripts/export_runs_to_onnx.py` (đọc từ checkpoint `best.pt`).
 * Khi export lại ONNX, hãy chạy lại script để cập nhật file này.
 *
 * Thiết kế đã thu về **7 lớp cảm xúc cơ bản** (angry, disgust, fear,
 * happy, sad, surprise, neutral) — khớp với checkpoint thực tế trong repo.
 * Model và giao diện dùng chung một thứ tự lớp nên index ánh xạ là đồng nhất.
 */

/** Số lớp thật của model đang load (khớp output của file ONNX: 7 lớp). */
export const MODEL_NUM_CLASSES = 7;

/** Số lớp hiển thị trên giao diện (6 cảm xúc cơ bản — đã bỏ disgust). */
export const UI_NUM_CLASSES = 6;

/**
 * Ánh xạ index của model (0..MODEL_NUM_CLASSES-1) -> index trong EMOTION_KEYS.
 * Model 7 lớp theo thứ tự: angry(0), disgust(1), fear(2), happy(3), sad(4), surprise(5), neutral(6)
 * -> bỏ disgust (-1), giữ 6 lớp: angry(0), fear(1), happy(2), sad(3), surprise(4), neutral(5).
 */
export const MODEL_TO_UI_INDEX: number[] = [0, -1, 1, 2, 3, 4, 5];

/** Mean/std chuẩn hóa của nhánh MẶT (đọc từ checkpoint). */
export const FACE_MEAN = 0.45973809339708105;
export const FACE_STD = 0.26670357462994954;

/** Kích thước ảnh đầu vào của FaceCNN (ResNet-18 đã resize trong forward). */
export const FACE_INPUT_SIZE = 96;

/** Mean/std chuẩn hóa của nhánh TIẾNG (đọc từ checkpoint, thang dB). */
export const AUDIO_MEAN = -58.323137777396916;
export const AUDIO_STD = 21.02955060542119;
