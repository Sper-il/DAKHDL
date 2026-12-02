/**
 * Cấu hình runtime của model đang chạy trên web.
 *
 * ⚠️ KHÔNG hardcode ở nhiều nơi. Giá trị dưới đây được sinh tự động bởi
 * `web/scripts/export_runs_to_onnx.py` (đọc từ checkpoint `best.pt`).
 * Khi export lại ONNX, hãy chạy lại script để cập nhật file này.
 *
 * Hiện tại checkpoint thực tế trong repo là **7 lớp** (angry..neutral),
 * khác với bản `runs_metadata.json` gốc (10 lớp). Vì vậy:
 *  - `MODEL_NUM_CLASSES` = số lớp thật của model (7)
 *  - `MODEL_TO_UI_INDEX` = ánh xạ index của model -> vị trí trong EMOTION_KEYS (10 lớp)
 *  - 3 lớp UI không có model (contempt, boredom, excited) luôn nhận xác suất 0.
 */

/** Số lớp thật của model đang load (khớp output của file ONNX). */
export const MODEL_NUM_CLASSES = 7;

/** Số lớp hiển thị trên giao diện (10 cảm xúc). */
export const UI_NUM_CLASSES = 10;

/**
 * Ánh xạ index của model (0..MODEL_NUM_CLASSES-1) -> index trong EMOTION_KEYS (10 lớp).
 * Model 7 lớp theo thứ tự: angry, disgust, fear, happy, sad, surprise, neutral
 * -> khớp với 7 phần tử đầu của EMOTION_KEYS.
 */
export const MODEL_TO_UI_INDEX: number[] = [0, 1, 2, 3, 4, 5, 6];

/** Mean/std chuẩn hóa của nhánh MẶT (đọc từ checkpoint). */
export const FACE_MEAN = 0.45973809339708105;
export const FACE_STD = 0.26670357462994954;

/** Kích thước ảnh đầu vào của FaceCNN (ResNet-18 đã resize trong forward). */
export const FACE_INPUT_SIZE = 96;

/** Mean/std chuẩn hóa của nhánh TIẾNG (đọc từ checkpoint, thang dB). */
export const AUDIO_MEAN = -58.323137777396916;
export const AUDIO_STD = 21.02955060542119;
