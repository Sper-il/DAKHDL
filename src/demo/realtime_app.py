"""
Nhận diện cảm xúc thời gian thực (Micro + Camera) - Mô hình kết hợp đa phương thức (FaceCNN + AudioCNN).
Tương thích với Model-face-audio-test (ResNet-18 ảnh xám 48x48/96x96 + AudioCNN phổ Mel 128x128).

Cách chạy (từ gốc repo):
  python -m src.demo.realtime_app
  hoặc chỉ định checkpoint cụ thể:
  python -m src.demo.realtime_app --face-ckpt results/runs/<ts>/best.pt --audio-ckpt results/runs/<ts>/best.pt
"""
import argparse
import glob
import os
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
# Sửa 2026-12-04 (D-19): bỏ `torchaudio` — mel dùng chuẩn canonical `src/data/mel.py`.

try:
    from PIL import Image, ImageDraw, ImageFont
    CO_THU_VIEN_PIL = True
except ImportError:
    CO_THU_VIEN_PIL = False

BO_NHO_DEM_FONT = {}
DANH_SACH_FONT_HE_THONG = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
]


def _lay_font_chu(co_chu: int):
    """Tải và lưu đệm font TrueType hỗ trợ tiếng Việt có dấu theo kích thước `co_chu`."""
    if co_chu in BO_NHO_DEM_FONT:
        return BO_NHO_DEM_FONT[co_chu]
    if CO_THU_VIEN_PIL:
        for duong_dan_font in DANH_SACH_FONT_HE_THONG:
            if os.path.exists(duong_dan_font):
                try:
                    font = ImageFont.truetype(duong_dan_font, co_chu)
                    BO_NHO_DEM_FONT[co_chu] = font
                    return font
                except Exception:
                    pass
    BO_NHO_DEM_FONT[co_chu] = None
    return None


def ve_danh_sach_chu_tieng_viet(
    khung_hinh: np.ndarray,
    danh_sach_chu: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]],
) -> np.ndarray:
    """Vẽ danh sách chữ tiếng Việt có dấu lên khung hình BGR bằng Pillow (tự chuyển về cv2 nếu thiếu font).
    Mỗi phần tử trong `danh_sach_chu`: (noi_dung_chu, (toa_do_x, toa_do_y), co_chu_px, mau_bgr).
    """
    if not danh_sach_chu:
        return khung_hinh
    if CO_THU_VIEN_PIL and _lay_font_chu(danh_sach_chu[0][2]) is not None:
        anh_pil = Image.fromarray(cv2.cvtColor(khung_hinh, cv2.COLOR_BGR2RGB))
        bo_ve = ImageDraw.Draw(anh_pil)
        for noi_dung, (toa_do_x, toa_do_y), co_chu, (mau_b, mau_g, mau_r) in danh_sach_chu:
            font = _lay_font_chu(co_chu)
            bo_ve.text((toa_do_x, max(0, toa_do_y - int(co_chu * 0.85))), noi_dung, font=font, fill=(mau_r, mau_g, mau_b))
        return cv2.cvtColor(np.asarray(anh_pil), cv2.COLOR_RGB2BGR)
    for noi_dung, (toa_do_x, toa_do_y), co_chu, mau_bgr in danh_sach_chu:
        cv2.putText(
            khung_hinh, noi_dung, (toa_do_x, toa_do_y),
            cv2.FONT_HERSHEY_SIMPLEX, max(0.4, co_chu / 32.0), mau_bgr, 1 if co_chu < 20 else 2
        )
    return khung_hinh


# Import tương đối (module nằm trong src/demo/)
from ..data.labels import CHI_SO_MAT_7_SANG_4, lay_ten_lop, lay_ten_lop_vi
from ..models.architectures import AudioCNN, FaceCNN

# Gốc repo (để tìm file cascade Haar ở gốc và checkpoint trong results/runs/)
THU_MUC_GOC_REPO = Path(__file__).resolve().parents[2]
THU_MUC_HIEN_TAI = THU_MUC_GOC_REPO

# ==========================================
# HẰNG SỐ CẤU HÌNH THỜI GIAN THỰC
# ==========================================
TAN_SO_LAY_MAU = 16000                                   # Tần số lấy mẫu âm thanh chuẩn (16 kHz)
SO_GIAY_AM_THANH = 3.0                                   # Độ dài cửa sổ trượt âm thanh (3 giây)
SO_MAU_AM_THANH = int(TAN_SO_LAY_MAU * SO_GIAY_AM_THANH) # Tổng số mẫu âm thanh trong bộ đệm (48,000 mẫu)
NGUONG_RMS_TOI_THIEU = 0.005                             # Ngưỡng năng lượng RMS tối thiểu để coi là có tiếng nói

KICH_THUOC_ANH_MAT = 48                                  # Kích thước ảnh mặt cắt chuẩn trước khi đưa vào FaceCNN
KICH_THUOC_PHO_MEL = 128                                 # Kích thước phổ Mel 128x128 cho AudioCNN

FPS_MUC_TIEU = 60                                        # Tốc độ khung hình hiển thị mục tiêu (60 FPS)
CHU_KY_SUY_LUAN_GIAY = 0.35                              # Khoảng thời gian (giây) giữa 2 lần chạy mô hình dự đoán
HE_SO_LAM_MUOT_XAC_SUAT = 0.6                            # Hệ số trung bình trượt EMA làm mượt xác suất
THOI_GIAN_MAT_MAT_TOI_DA = 1.0                           # Số giây mất mặt liên tiếp trước khi tắt nhánh mặt


# ==========================================
# BỘ BIẾN ĐỔI DỮ LIỆU & PHÁT HIỆN KHUÔN MẶT
# ==========================================
# Sửa 2026-12-04 (D-19): bỏ `torchaudio` — mel dùng chuẩn canonical `src/data/mel.py`
# (librosa, min -80 dB), khớp tuyệt đối checkpoint audio + web client.
# Giữ 2 tên biến để không phá code gọi cũ (giá trị None = không dùng nữa).
bo_bien_doi_mel = None
bo_doi_sang_db = None

TEN_FILE_HAAR = "haarcascade_frontalface_default.xml"
# Đường dẫn được sắp theo thứ tự ưu tiên: bản lưu trong repo (`src/demo/assets/`)
# trước, rồi các vị trí lịch sử để không phá máy đã cấu hình sẵn.
_danh_sach_ung_vien_haar = [
    THU_MUC_GOC_REPO / "src" / "demo" / "assets" / TEN_FILE_HAAR,
    THU_MUC_GOC_REPO / TEN_FILE_HAAR,
    THU_MUC_HIEN_TAI.parent / TEN_FILE_HAAR,
]
_duong_dan_haar = None
for duong_dan_thu in _danh_sach_ung_vien_haar:
    if duong_dan_thu.exists():
        _duong_dan_haar = str(duong_dan_thu)
        break
if _duong_dan_haar is None and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
    _duong_dan_haar = cv2.data.haarcascades + TEN_FILE_HAAR

# `opencv-python >= 5.0` đã bỏ `cv2.CascadeClassifier` (Haar cascade) — chỉ còn detector DNN.
# Ưu tiên `FaceDetectorYN` (YuNet) nếu có; nếu không thì dùng Haar cascade khi bản OpenCV còn hỗ trợ.
bo_phat_hien_mat = None
bo_phat_hien_mat_yunet = None

if hasattr(cv2, "FaceDetectorYN"):
    try:
        bo_phat_hien_mat_yunet = cv2.FaceDetectorYN_create()
        # YuNet cần model ONNX; nạp nếu có sẵn trong repo, nếu không thì để None
        _duong_dan_yunet = THU_MUC_GOC_REPO / "web" / "public" / "models" / "face_detection_yunet_2023mar.onnx"
        if _duong_dan_yunet.is_file():
            bo_phat_hien_mat_yunet.setInputSize((320, 320))
            bo_phat_hien_mat_yunet.setModel(str(_duong_dan_yunet))
        else:
            bo_phat_hien_mat_yunet = None
    except Exception:  # noqa: BLE001 - thiếu model thì fallback Haar
        bo_phat_hien_mat_yunet = None

if bo_phat_hien_mat_yunet is None and hasattr(cv2, "CascadeClassifier"):
    bo_phat_hien_mat = cv2.CascadeClassifier(_duong_dan_haar if _duong_dan_haar else TEN_FILE_HAAR)


def phat_hien_khuon_mat(anh_xam_nho, ty_le_thu: float = 0.5):
    """Phát hiện khuôn mặt trong ảnh xám đã thu nhỏ -> khung [x, y, rong, cao] (đã nhân lại tỉ lệ).

    Hỗ trợ 2 backend:
      - `FaceDetectorYN` (YuNet) — ưu tiên, có sẵn ở `opencv-python >= 5.0`.
      - `CascadeClassifier` (Haar) — fallback cho bản OpenCV cũ.

    Trả về `None` nếu không phát hiện được.
    """
    if bo_phat_hien_mat_yunet is not None:
        try:
            _, ky_xam = bo_phat_hien_mat_yunet.detect(anh_xam_nho)
            if ky_xam is not None and len(ky_xam) > 0:
                # YuNet trả về (x, y, rong, cao, điểm mắt...) cho từng khuôn mặt
                khung = np.asarray(ky_xam[0][:4], dtype=np.float32) / max(ty_le_thu, 1e-6)
                return khung
            return None
        except Exception:  # noqa: BLE001 - lỗi detector -> thử backend còn lại
            pass

    if bo_phat_hien_mat is not None and not bo_phat_hien_mat.empty():
        danh_sach = bo_phat_hien_mat.detectMultiScale(
            anh_xam_nho, 1.2, 4, minSize=(int(50 * ty_le_thu), int(50 * ty_le_thu))
        )
        if len(danh_sach) > 0:
            khung = np.array(max(danh_sach, key=lambda b: b[2] * b[3]),
                             dtype=np.float32) / max(ty_le_thu, 1e-6)
            return khung
    return None


def cat_khuon_mat(anh_xam, khung_bao):
    """Cắt vùng khuôn mặt từ ảnh xám, mở rộng lề 10%, thu phóng về 48x48 và cân bằng sáng histogram."""
    cao, rong = anh_xam.shape
    x, y, rong_khung, cao_khung = [int(gt) for gt in khung_bao]
    le = int(0.1 * max(rong_khung, cao_khung))
    x0, y0 = max(0, x - le), max(0, y - le)
    x1, y1 = min(rong, x + rong_khung + le), min(cao, y + cao_khung + le)
    anh_cat = anh_xam[y0:y1, x0:x1]
    if anh_cat.size == 0:
        return None
    anh_cat = cv2.resize(anh_cat, (KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(anh_cat)


def anh_mat_sang_tensor(anh_cat_xam, trung_binh=0.5, do_lech_chuan=0.5):
    """Chuyển ảnh xám uint8 (48, 48) -> tensor chuẩn hóa Z-score [1, 1, 48, 48]."""
    mang = anh_cat_xam.astype(np.float32) / 255.0
    mang = (mang - trung_binh) / (do_lech_chuan + 1e-6)
    return torch.from_numpy(mang).unsqueeze(0).unsqueeze(0)


def am_thanh_sang_tensor(bo_dem_am_thanh, trung_binh=0.0, do_lech_chuan=1.0):
    """Chuyển mảng sóng âm float32 16kHz -> tensor phổ Mel-spectrogram chuẩn hóa [1, 1, 128, 128].

    ⚠️ Sửa 2026-12-04 (D-19): trước đây dùng torchaudio (`n_fft=1024`,
    `AmplitudeToDB` mặc định `ref=1.0`) → lệch trung bình **18,7 dB**, cực đại **66 dB**
    so với checkpoint audio → accuracy realtime suy giảm. Nay dùng chuẩn canonical
    `src/data/mel.py` (librosa, `n_fft=2048`, `power_to_db(ref=max, top_db=80)`),
    khớp **tuyệt đối** checkpoint + web client.
    """
    from ..data.mel import wav_sang_mel_128
    pho_mel = wav_sang_mel_128(np.asarray(bo_dem_am_thanh, dtype=np.float32), TAN_SO_LAY_MAU)
    pho_mel = (pho_mel - trung_binh) / (do_lech_chuan + 1e-6)
    return torch.from_numpy(pho_mel).float().unsqueeze(0).unsqueeze(0)


def tim_checkpoint_moi_nhat(mau_tim_kiem):
    """Tìm đường dẫn file checkpoint mới nhất theo mẫu glob `mau_tim_kiem`."""
    ket_qua = sorted(glob.glob(str(THU_MUC_HIEN_TAI / mau_tim_kiem)))
    return ket_qua[-1] if ket_qua else None


def nap_nhanh_mo_hinh(duong_dan_ckpt, ten_nhanh, so_lop_mac_dinh=7, thiet_bi="cpu"):
    """Nạp mô hình (FaceCNN hoặc AudioCNN) cùng thông số chuẩn hóa (mean, std) từ file checkpoint."""
    if not duong_dan_ckpt or not os.path.exists(duong_dan_ckpt):
        tb_mac_dinh = 0.5 if ten_nhanh == "face" else 0.0
        dlc_mac_dinh = 0.5 if ten_nhanh == "face" else 1.0
        return None, tb_mac_dinh, dlc_mac_dinh, so_lop_mac_dinh

    checkpoint = torch.load(duong_dan_ckpt, map_location=thiet_bi, weights_only=False)
    so_lop = checkpoint.get("num_classes", so_lop_mac_dinh)
    trung_binh = float(checkpoint.get("mean", 0.5 if ten_nhanh == "face" else 0.0))
    do_lech_chuan = float(checkpoint.get("std", 0.5 if ten_nhanh == "face" else 1.0))

    cfg_mo_hinh = checkpoint.get("cfg", {}).get("model", {})
    if ten_nhanh == "face":
        mo_hinh = FaceCNN(
            num_classes=so_lop,
            pretrained=False,
            remove_maxpool=bool(cfg_mo_hinh.get("remove_maxpool", False)),
            input_size=int(cfg_mo_hinh.get("input_size", KICH_THUOC_ANH_MAT)),
            dropout=float(cfg_mo_hinh.get("dropout", 0.0)),
        )
    else:
        mo_hinh = AudioCNN(
            num_classes=so_lop,
            dropout=float(cfg_mo_hinh.get("dropout", 0.3)),
        )

    trong_so = checkpoint["model"] if "model" in checkpoint else checkpoint
    mo_hinh.load_state_dict(trong_so)
    mo_hinh.to(thiet_bi)
    mo_hinh.eval()
    print(
        f"--> Đã nạp thành công nhánh {ten_nhanh.upper()} từ: {duong_dan_ckpt} "
        f"(mean={trung_binh:.3f}, std={do_lech_chuan:.3f}, số lớp={so_lop})"
    )
    return mo_hinh, trung_binh, do_lech_chuan, so_lop


# ==========================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
def chay_ung_dung_thoi_gian_thuc():
    bo_phan_tich = argparse.ArgumentParser(
        description="Nhận diện cảm xúc thời gian thực (Kết hợp Khuôn mặt + Giọng nói)"
    )
    bo_phan_tich.add_argument("--face-ckpt", type=str, default=None, help="Đường dẫn checkpoint best.pt của FaceCNN")
    bo_phan_tich.add_argument("--audio-ckpt", type=str, default=None, help="Đường dẫn checkpoint best.pt của AudioCNN")
    bo_phan_tich.add_argument("--w-face", type=float, default=0.5, help="Trọng số nhánh mặt (0.0 .. 1.0, mặc định 0.5)")
    bo_phan_tich.add_argument("--num-classes", type=int, default=7, help="Số lớp cảm xúc (4, 7 hoặc 10)")
    tham_so = bo_phan_tich.parse_args()

    import sounddevice as sd

    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị tính toán: {thiet_bi}")

    duong_dan_ckpt_mat = (
        tham_so.face_ckpt
        or tim_checkpoint_moi_nhat("results/runs/*/best.pt")
        or tim_checkpoint_moi_nhat("runs/face_*/best.pt")
    )
    duong_dan_ckpt_tieng = (
        tham_so.audio_ckpt
        or tim_checkpoint_moi_nhat("results/runs/*/best.pt")
        or tim_checkpoint_moi_nhat("runs/audio_*/best.pt")
    )

    mo_hinh_mat, tb_mat, dlc_mat, so_lop_mat = nap_nhanh_mo_hinh(
        duong_dan_ckpt_mat, "face", tham_so.num_classes, thiet_bi
    )
    mo_hinh_tieng, tb_tieng, dlc_tieng, so_lop_tieng = nap_nhanh_mo_hinh(
        duong_dan_ckpt_tieng, "audio", tham_so.num_classes, thiet_bi
    )

    # Nếu nhánh tiếng dùng 4 lớp (DataViet) còn nhánh mặt 7 lớp -> chiếu nhánh mặt về 4 lớp để hợp nhất
    so_lop = (
        so_lop_tieng if (mo_hinh_tieng and so_lop_tieng == 4)
        else (so_lop_mat if mo_hinh_mat else (so_lop_tieng if mo_hinh_tieng else tham_so.num_classes))
    )
    nhan_tieng_anh = lay_ten_lop(so_lop)
    nhan_tieng_viet = lay_ten_lop_vi(so_lop)

    if mo_hinh_mat is None and mo_hinh_tieng is None:
        print("\n[CHÚ Ý] Chưa tìm thấy checkpoint trong thư mục results/runs/!")
        print("  --> Ứng dụng sẽ chạy ở chế độ DEMO / KIỂM TRA tín hiệu (mô phỏng xác suất).")
        print("  --> Khi train xong, bạn chỉ cần để best.pt trong results/runs/<ts>/ "
              "hoặc dùng --face-ckpt / --audio-ckpt\n")

    trong_so_mat = float(tham_so.w_face)

    # ---- Luồng nền thu âm Micro ----
    bo_dem_am_thanh = np.zeros(SO_MAU_AM_THANH, dtype=np.float32)
    khoa_am_thanh = threading.Lock()
    hang_doi_am_thanh = queue.Queue()

    def ham_goi_lai_micro(du_lieu_vao, so_khung, thong_tin_thoi_gian, trang_thai):
        hang_doi_am_thanh.put(du_lieu_vao[:, 0].copy())

    def cap_nhat_bo_dem_am_thanh():
        nonlocal bo_dem_am_thanh
        while True:
            try:
                doan_am_moi = hang_doi_am_thanh.get(timeout=1)
            except queue.Empty:
                continue
            with khoa_am_thanh:
                bo_dem_am_thanh = np.roll(bo_dem_am_thanh, -len(doan_am_moi))
                bo_dem_am_thanh[-len(doan_am_moi):] = doan_am_moi[-SO_MAU_AM_THANH:]

    threading.Thread(target=cap_nhat_bo_dem_am_thanh, daemon=True).start()

    try:
        luong_micro = sd.InputStream(samplerate=TAN_SO_LAY_MAU, channels=1, callback=ham_goi_lai_micro)
        luong_micro.start()
        da_ket_noi_mic = True
    except Exception as loi:
        print(f"[Cảnh báo Mic] Không mở được microphone: {loi}")
        da_ket_noi_mic = False

    # ---- Khởi tạo Camera ----
    camera = None
    da_ket_noi_cam = False
    for chi_so_cam in [0, 1]:
        cam_thu = cv2.VideoCapture(chi_so_cam)
        if cam_thu.isOpened():
            cam_thu.set(cv2.CAP_PROP_FPS, FPS_MUC_TIEU)
            cam_thu.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cam_thu.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            doc_duoc, _ = cam_thu.read()
            if doc_duoc:
                camera = cam_thu
                da_ket_noi_cam = True
                print(f"--> Đã kết nối Camera (chỉ số {chi_so_cam}) - Mục tiêu: {FPS_MUC_TIEU} FPS")
                break
            cam_thu.release()

    if not da_ket_noi_cam:
        camera = cv2.VideoCapture(0)
        if camera.isOpened():
            camera.set(cv2.CAP_PROP_FPS, FPS_MUC_TIEU)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        da_ket_noi_cam = camera.isOpened()
        if not da_ket_noi_cam:
            print("[Cảnh báo Cam] Không mở được camera. Chế độ Camera sẽ tắt.")

    nguoi_dung_bat_cam, nguoi_dung_bat_mic = True, True
    khung_mat_muot, thoi_diem_thay_mat_cuoi = None, 0.0
    anh_mat_cat_moi_nhat = None
    so_dem_khung_hinh = 0

    lich_su_thoi_gian_fps = deque(maxlen=30)
    fps_hien_tai = 0.0
    khoang_cach_khung_hinh = 1.0 / FPS_MUC_TIEU

    xac_suat_muot = None
    thoi_diem_suy_luan_cuoi = 0.0
    chuoi_trang_thai, chuoi_che_do, mau_che_do = "Đang chờ tín hiệu...", "", (0, 0, 255)
    xs_mat_hien_thi, xs_tieng_hien_thi = None, None
    muc_am_luong_mic = 0.0

    print("\n--- PHÍM TẮT ---")
    print(" [C]: Bật/Tắt Camera  |  [M]: Bật/Tắt Micro")
    print(" [W]: Đổi trọng số kết hợp (0.7 -> 0.5 -> 0.3)  |  [Q]: Thoát\n")

    while True:
        bay_gio = time.time()
        lich_su_thoi_gian_fps.append(bay_gio)
        if len(lich_su_thoi_gian_fps) > 1:
            fps_hien_tai = (len(lich_su_thoi_gian_fps) - 1) / (lich_su_thoi_gian_fps[-1] - lich_su_thoi_gian_fps[0])

        doc_duoc, khung_hinh = camera.read() if (da_ket_noi_cam and nguoi_dung_bat_cam) else (False, None)
        cam_dang_hoat_dong = bool(doc_duoc) and nguoi_dung_bat_cam
        danh_sach_chu_ve = []
        if not cam_dang_hoat_dong:
            khung_hinh = np.zeros((720, 1280, 3), dtype=np.uint8)
            danh_sach_chu_ve.append(("ĐANG TẮT CAMERA (Chế độ riêng tư)", (350, 360), 30, (0, 0, 255)))

        # 1. Phát hiện & cắt khuôn mặt (thu nhỏ 0.5 mỗi 3 khung hình để giữ 60 FPS)
        if cam_dang_hoat_dong and (bo_phat_hien_mat_yunet is not None
                                  or (bo_phat_hien_mat is not None
                                      and not bo_phat_hien_mat.empty())):
            anh_xam = cv2.cvtColor(khung_hinh, cv2.COLOR_BGR2GRAY)
            if so_dem_khung_hinh % 3 == 0:
                ty_le_thu = 0.5
                anh_xam_nho = cv2.resize(anh_xam, (0, 0), fx=ty_le_thu, fy=ty_le_thu)
                khung_tim_thay = phat_hien_khuon_mat(anh_xam_nho, ty_le_thu)
                if khung_tim_thay is not None:
                    khung_lon_nhat = khung_tim_thay
                    khung_mat_muot = (
                        khung_lon_nhat if khung_mat_muot is None else 0.7 * khung_mat_muot + 0.3 * khung_lon_nhat
                    )
                    thoi_diem_thay_mat_cuoi = bay_gio

            if khung_mat_muot is not None and (bay_gio - thoi_diem_thay_mat_cuoi) < THOI_GIAN_MAT_MAT_TOI_DA:
                anh_cat = cat_khuon_mat(anh_xam, khung_mat_muot)
                if anh_cat is not None:
                    anh_mat_cat_moi_nhat = anh_cat
                x, y, rong_k, cao_k = [int(gt) for gt in khung_mat_muot]
                cv2.rectangle(khung_hinh, (x, y), (x + rong_k, y + cao_k), (0, 255, 0), 2)
        so_dem_khung_hinh += 1

        # 2. Đọc âm thanh từ Micro
        with khoa_am_thanh:
            du_lieu_am_thanh = bo_dem_am_thanh.copy()
        mic_dang_hoat_dong = nguoi_dung_bat_mic and da_ket_noi_mic
        muc_am_luong_mic = float(np.sqrt(np.mean(du_lieu_am_thanh ** 2))) if mic_dang_hoat_dong else 0.0
        co_tieng_noi = mic_dang_hoat_dong and muc_am_luong_mic > NGUONG_RMS_TOI_THIEU

        # 3. Kiểm tra trạng thái có mặt
        co_khuon_mat = (
            cam_dang_hoat_dong
            and (khung_mat_muot is not None)
            and (bay_gio - thoi_diem_thay_mat_cuoi < THOI_GIAN_MAT_MAT_TOI_DA)
            and (anh_mat_cat_moi_nhat is not None)
        )

        # 4. Xác định chế độ hoạt động
        if co_tieng_noi and co_khuon_mat:
            chuoi_che_do = f"CHẾ ĐỘ: KẾT HỢP MẶT + GIỌNG NÓI (W_mặt={trong_so_mat:.2f})"
            mau_che_do = (0, 255, 0)
        elif co_tieng_noi:
            chuoi_che_do = "CHẾ ĐỘ: CHỈ DÙNG GIỌNG NÓI"
            mau_che_do = (0, 255, 255)
        elif co_khuon_mat:
            chuoi_che_do = "CHẾ ĐỘ: CHỈ DÙNG KHUÔN MẶT"
            mau_che_do = (255, 255, 0)
        else:
            chuoi_che_do = "CHẾ ĐỘ: CHỜ TÍN HIỆU (Nói hoặc đưa mặt vào khung hình)"
            mau_che_do = (0, 0, 255)

        # 5. Suy luận định kỳ & kết hợp xác suất (Late Fusion)
        if bay_gio - thoi_diem_suy_luan_cuoi >= CHU_KY_SUY_LUAN_GIAY:
            thoi_diem_suy_luan_cuoi = bay_gio
            if not co_khuon_mat and not co_tieng_noi:
                xac_suat_muot = None
                chuoi_trang_thai = "Đang chờ tín hiệu..."
                xs_mat_hien_thi, xs_tieng_hien_thi = None, None
            else:
                xs_mat, xs_tieng = None, None

                if co_khuon_mat:
                    if mo_hinh_mat is not None:
                        tensor_mat = anh_mat_sang_tensor(anh_mat_cat_moi_nhat, tb_mat, dlc_mat).to(thiet_bi)
                        with torch.no_grad():
                            logits_mat = mo_hinh_mat(tensor_mat)
                            xs_mat = F.softmax(logits_mat, dim=-1).cpu().numpy()[0]
                        if so_lop == 4 and len(xs_mat) == 7:
                            xs_mat = xs_mat[CHI_SO_MAT_7_SANG_4]
                            xs_mat = xs_mat / (xs_mat.sum() + 1e-9)
                    else:
                        xs_mat = np.ones(so_lop, dtype=np.float32) / so_lop

                if co_tieng_noi:
                    if mo_hinh_tieng is not None:
                        tensor_tieng = am_thanh_sang_tensor(du_lieu_am_thanh, tb_tieng, dlc_tieng).to(thiet_bi)
                        with torch.no_grad():
                            logits_tieng = mo_hinh_tieng(tensor_tieng)
                            xs_tieng = F.softmax(logits_tieng, dim=-1).cpu().numpy()[0]
                    else:
                        xs_tieng = np.ones(so_lop, dtype=np.float32) / so_lop

                xs_mat_hien_thi, xs_tieng_hien_thi = xs_mat, xs_tieng

                if xs_mat is not None and xs_tieng is not None:
                    xs_ket_hop = trong_so_mat * xs_mat + (1.0 - trong_so_mat) * xs_tieng
                elif xs_mat is not None:
                    xs_ket_hop = xs_mat
                else:
                    xs_ket_hop = xs_tieng

                xac_suat_muot = (
                    xs_ket_hop if xac_suat_muot is None
                    else HE_SO_LAM_MUOT_XAC_SUAT * xac_suat_muot + (1.0 - HE_SO_LAM_MUOT_XAC_SUAT) * xs_ket_hop
                )
                lop_du_doan = int(np.argmax(xac_suat_muot))
                chuoi_trang_thai = f"Cảm xúc: {nhan_tieng_viet[lop_du_doan]} - {xac_suat_muot[lop_du_doan] * 100:.1f}%"

        # 6. Vẽ giao diện hiển thị tiếng Việt
        cv2.rectangle(khung_hinh, (0, 0), (khung_hinh.shape[1], 85), (20, 20, 20), -1)
        danh_sach_chu_ve.append((chuoi_che_do, (20, 32), 20, mau_che_do))
        danh_sach_chu_ve.append((chuoi_trang_thai, (20, 70), 27, (255, 255, 255)))

        mau_fps = (0, 255, 0) if fps_hien_tai >= 50 else ((0, 255, 255) if fps_hien_tai >= 30 else (0, 100, 255))
        danh_sach_chu_ve.append((f"FPS: {fps_hien_tai:.1f}", (khung_hinh.shape[1] - 150, 32), 20, mau_fps))

        if xac_suat_muot is not None:
            bang_x, bang_y = 20, 105
            cv2.rectangle(
                khung_hinh, (bang_x - 10, bang_y - 10),
                (bang_x + 370, bang_y + so_lop * 26 + 10), (30, 30, 30), -1
            )
            for chi_so, (_, ten_vi, xs_lop) in enumerate(zip(nhan_tieng_anh, nhan_tieng_viet, xac_suat_muot)):
                dong_y = bang_y + chi_so * 26
                chuoi_nhan = f"{ten_vi[:12]:<12}"
                danh_sach_chu_ve.append((chuoi_nhan, (bang_x, dong_y + 17), 15, (220, 220, 220)))
                do_dai_thanh = int(190 * xs_lop)
                mau_thanh = (0, 215, 255) if xs_lop == xac_suat_muot.max() else (180, 130, 70)
                cv2.rectangle(khung_hinh, (bang_x + 110, dong_y + 4), (bang_x + 110 + do_dai_thanh, dong_y + 19), mau_thanh, -1)
                danh_sach_chu_ve.append((f"{xs_lop * 100:.1f}%", (bang_x + 308, dong_y + 17), 14, (200, 200, 200)))

        hop_phu_x = khung_hinh.shape[1] - 390
        cv2.rectangle(khung_hinh, (hop_phu_x - 10, 95), (khung_hinh.shape[1] - 20, 175), (30, 30, 30), -1)
        if xs_mat_hien_thi is not None:
            lop_mat = int(np.argmax(xs_mat_hien_thi))
            danh_sach_chu_ve.append(
                (f"Khuôn mặt: {nhan_tieng_viet[lop_mat]} ({xs_mat_hien_thi[lop_mat]*100:.1f}%)", (hop_phu_x, 127), 17, (255, 255, 0))
            )
        else:
            danh_sach_chu_ve.append(("Khuôn mặt: [Không thấy mặt]", (hop_phu_x, 127), 17, (150, 150, 150)))

        if xs_tieng_hien_thi is not None:
            lop_tieng = int(np.argmax(xs_tieng_hien_thi))
            danh_sach_chu_ve.append(
                (f"Giọng nói : {nhan_tieng_viet[lop_tieng]} ({xs_tieng_hien_thi[lop_tieng]*100:.1f}%)", (hop_phu_x, 159), 17, (0, 255, 255))
            )
        else:
            danh_sach_chu_ve.append(("Giọng nói : [Không có tiếng]", (hop_phu_x, 159), 17, (150, 150, 150)))

        day_y = khung_hinh.shape[0] - 20
        cv2.rectangle(khung_hinh, (0, khung_hinh.shape[0] - 60), (khung_hinh.shape[1], khung_hinh.shape[0]), (20, 20, 20), -1)
        danh_sach_chu_ve.append((f"Âm lượng Mic (RMS): {muc_am_luong_mic:.4f}", (20, day_y - 14), 15, (180, 180, 180)))
        do_dai_mic = min(150, int(muc_am_luong_mic / 0.05 * 150))
        cv2.rectangle(khung_hinh, (220, day_y - 25), (220 + 150, day_y - 13), (60, 60, 60), 1)
        cv2.rectangle(
            khung_hinh, (220, day_y - 25), (220 + do_dai_mic, day_y - 13),
            (0, 255, 0) if co_tieng_noi else (100, 100, 100), -1
        )
        danh_sach_chu_ve.append(
            ("[C]: Bật/Tắt Cam  |  [M]: Bật/Tắt Mic  |  [W]: Đổi trọng số (W_mặt)  |  [Q]: Thoát",
             (20, day_y + 10), 15, (200, 200, 200))
        )

        khung_hinh = ve_danh_sach_chu_tieng_viet(khung_hinh, danh_sach_chu_ve)
        cv2.imshow("Nhận diện Cảm xúc Đa phương thức (Late Fusion)", khung_hinh)

        thoi_gian_xu_ly = time.time() - bay_gio
        cho_ms = max(1, int((khoang_cach_khung_hinh - thoi_gian_xu_ly) * 1000))
        phim_bam = cv2.waitKey(cho_ms) & 0xFF
        if phim_bam == ord("q"):
            break
        elif phim_bam == ord("c"):
            nguoi_dung_bat_cam = not nguoi_dung_bat_cam
            anh_mat_cat_moi_nhat = None
        elif phim_bam == ord("m"):
            nguoi_dung_bat_mic = not nguoi_dung_bat_mic
        elif phim_bam == ord("w"):
            if abs(trong_so_mat - 0.5) < 0.05:
                trong_so_mat = 0.7
            elif abs(trong_so_mat - 0.7) < 0.05:
                trong_so_mat = 0.3
            else:
                trong_so_mat = 0.5
            print(f"--> Đã đổi trọng số kết hợp: W_mặt={trong_so_mat:.2f}, W_tiếng={1.0 - trong_so_mat:.2f}")

    if da_ket_noi_cam and camera is not None:
        camera.release()
    if da_ket_noi_mic:
        try:
            luong_micro.stop()
            luong_micro.close()
        except Exception:
            pass
    cv2.destroyAllWindows()
    for _ in range(5):
        cv2.waitKey(1)


# Bí danh tiếng Anh giữ tương thích ngược
_get_font = _lay_font_chu
draw_texts_vi = ve_danh_sach_chu_tieng_viet
crop_face = cat_khuon_mat
face_to_tensor = anh_mat_sang_tensor
audio_to_tensor = am_thanh_sang_tensor
find_latest_ckpt = tim_checkpoint_moi_nhat
load_model_branch = nap_nhanh_mo_hinh
main = chay_ung_dung_thoi_gian_thuc

if __name__ == "__main__":
    chay_ung_dung_thoi_gian_thuc()
