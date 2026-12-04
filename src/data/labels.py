"""Thứ tự nhãn cảm xúc dùng chung cho cả nhánh khuôn mặt và nhánh giọng nói.

Thiết kế đã thu về **7 lớp cảm xúc cơ bản** (angry, disgust, fear, happy,
sad, surprise, neutral) — khớp với checkpoint đã train (`results/runs/*/best.pt`).
Ba lớp mở rộng (contempt, boredom, excited) đã được loại bỏ khỏi thiết kế.
"""

# Danh sách 7 nhãn cảm xúc tiếng Anh chuẩn (giữ tên khóa tiếng Anh để khớp với file CSV và results.json)
DANH_SACH_CAM_XUC_EN = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTIONS = DANH_SACH_CAM_XUC_EN  # Bí danh giữ tương thích ngược

# Danh sách 7 nhãn cảm xúc tiếng Việt có dấu tương ứng
DANH_SACH_CAM_XUC_VI = ["Giận dữ", "Ghê tởm", "Sợ hãi", "Vui vẻ", "Buồn", "Ngạc nhiên",
                        "Trung tính"]
EMOTIONS_VI = DANH_SACH_CAM_XUC_VI  # Bí danh giữ tương thích ngược

# Bộ 4 lớp cảm xúc dùng cho DataViet (trợ lý tâm sự tiếng Việt) & chỉ số ánh xạ từ mô hình 7 lớp
CAM_XUC_4_LOP_EN = ["angry", "happy", "sad", "neutral"]
CAM_XUC_4_LOP_VI = ["Giận dữ", "Vui vẻ", "Buồn", "Trung tính"]
CHI_SO_MAT_7_SANG_4 = [0, 3, 4, 6]  # 0=angry, 3=happy, 4=sad, 6=neutral

EMOTIONS_4 = CAM_XUC_4_LOP_EN
EMOTIONS_4_VI = CAM_XUC_4_LOP_VI
FACE7_TO_4_IDX = CHI_SO_MAT_7_SANG_4

# Số lớp chuẩn của project (thang cảm xúc cơ bản)
NUM_CLASSES = len(DANH_SACH_CAM_XUC_EN)


def lay_ten_lop(so_lop: int):
    """Trả về danh sách tên lớp tiếng Anh (4 = bộ tâm sự DataViet, 7 = chuẩn project)."""
    if so_lop == 4:
        return CAM_XUC_4_LOP_EN
    if not 2 <= so_lop <= len(DANH_SACH_CAM_XUC_EN):
        raise ValueError(f"so_lop (num_classes) phải trong khoảng 2..{len(DANH_SACH_CAM_XUC_EN)}, nhận {so_lop}")
    return DANH_SACH_CAM_XUC_EN[:so_lop]


def lay_ten_lop_vi(so_lop: int):
    """Trả về danh sách tên lớp tiếng Việt có dấu tương ứng với `lay_ten_lop(so_lop)`."""
    if so_lop == 4:
        return CAM_XUC_4_LOP_VI
    return DANH_SACH_CAM_XUC_VI[:so_lop]


# Bí danh hàm tiếng Anh để giữ tương thích với các file/notebook gọi tên cũ
class_names = lay_ten_lop
class_names_vi = lay_ten_lop_vi
