"""Các hàm đọc và tiền xử lý dữ liệu thuần NumPy/Pandas (không phụ thuộc PyTorch).

Cấu trúc dữ liệu mong đợi (đúng như data.zip và data_datviet.zip của dự án):
    <data_root>/data/splits/face_{train,val,test}.csv          cột: label, pixels, (Usage)
    <data_root>/data/splits/audio_{train,val,test}_proc.csv    cột: mel_path, label, (speaker, source)
    <data_root>/data/processed/audio/...npy                    Mel-spectrogram 128x128 (dB, -80..0)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KICH_THUOC_ANH_MAT = 48
KICH_THUOC_PHO_MEL = (128, 128)
FACE_SIZE = KICH_THUOC_ANH_MAT  # Bí danh giữ tương thích ngược
MEL_SHAPE = KICH_THUOC_PHO_MEL


# ----------------------------------------------------------------- đường dẫn
def tim_thu_muc_splits(thu_muc_goc) -> Path:
    """Tìm thư mục chứa các file CSV chia tập (data/splits hoặc splits)."""
    goc = Path(thu_muc_goc)
    for ung_vien in (goc / "data" / "splits", goc / "splits"):
        if ung_vien.is_dir():
            return ung_vien
    raise FileNotFoundError(
        f"Không thấy thư mục splits trong {goc}. Cần <data_root>/data/splits "
        f"(data_root là thư mục chứa thư mục 'data' sau khi giải nén data.zip)."
    )


def duong_dan_csv_split(thu_muc_splits, nhanh: str, tap_chia: str) -> Path:
    """Trả về đường dẫn file CSV tương ứng với nhánh ('face' | 'audio') và tập ('train' | 'val' | 'test')."""
    ten_file = {"face": f"face_{tap_chia}.csv", "audio": f"audio_{tap_chia}_proc.csv"}[nhanh]
    duong_dan = Path(thu_muc_splits) / ten_file
    if not duong_dan.is_file():
        raise FileNotFoundError(f"Thiếu file {duong_dan}")
    return duong_dan


def giai_quyet_duong_dan(thu_muc_goc, danh_sach_tuong_doi):
    """Giải quyết danh sách đường dẫn `mel_path` trong CSV thành đường dẫn thực tế tồn tại trên đĩa."""
    goc = Path(thu_muc_goc)
    danh_sach_tuong_doi = [str(duong_dan).replace("\\", "/") for duong_dan in danh_sach_tuong_doi]
    if not danh_sach_tuong_doi:
        return []
    cac_mau_thu = [
        lambda r: Path(r) if Path(r).is_absolute() else goc / r,
        lambda r: goc / "data" / r,
        lambda r: goc.parent / r,
        lambda r: goc / r[5:] if r.startswith("data/") else goc / r,
    ]
    for mau in cac_mau_thu:
        if mau(danh_sach_tuong_doi[0]).exists():
            ket_qua = [mau(r) for r in danh_sach_tuong_doi]
            file_thieu = [p for p in ket_qua if not p.exists()]
            if file_thieu:
                raise FileNotFoundError(f"Thiếu {len(file_thieu)} file, ví dụ: {file_thieu[:3]}")
            return ket_qua
    raise FileNotFoundError(
        f"Không tìm thấy {danh_sach_tuong_doi[0]!r} dưới data_root={goc}. "
        f"Hãy chỉnh data_root cho đúng (thư mục chứa thư mục 'data')."
    )


# ----------------------------------------------------------------- bộ nhớ đệm (cache)
def _duong_dan_cache(thu_muc_cache, nhan_cache: str, duong_dan_csv: Path):
    """Tạo đường dẫn file cache .npy gắn với kích thước và thời gian sửa đổi của file CSV."""
    if not thu_muc_cache:
        return None
    thong_tin_file = duong_dan_csv.stat()
    thu_muc = Path(thu_muc_cache)
    thu_muc.mkdir(parents=True, exist_ok=True)
    return thu_muc / f"{nhan_cache}_{duong_dan_csv.stem}_{thong_tin_file.st_size}_{int(thong_tin_file.st_mtime)}.npy"


# ----------------------------------------------------------------- nhánh khuôn mặt
def _phan_tich_chuoi_pixel(cot_pixels) -> np.ndarray:
    """Chuyển cột chuỗi 2,304 số nguyên cách nhau bởi dấu cách thành mảng uint8 [N, 48, 48]."""
    so_mau = len(cot_pixels)
    mang_anh = np.empty((so_mau, KICH_THUOC_ANH_MAT * KICH_THUOC_ANH_MAT), dtype=np.uint8)
    for chi_so, chuoi in enumerate(cot_pixels.values):
        danh_sach_so = list(map(int, str(chuoi).split()))
        if len(danh_sach_so) != KICH_THUOC_ANH_MAT * KICH_THUOC_ANH_MAT:
            raise ValueError(
                f"Dòng {chi_so}: cần {KICH_THUOC_ANH_MAT * KICH_THUOC_ANH_MAT} pixel, thấy {len(danh_sach_so)}"
            )
        mang_anh[chi_so] = danh_sach_so
    return mang_anh.reshape(so_mau, KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT)


def _doc_anh_tu_duong_dan(danh_sach_duong_dan) -> np.ndarray:
    """Đọc danh sách file ảnh (.png/.jpg) sang mảng ảnh xám uint8 [N, 48, 48]."""
    from PIL import Image

    so_mau = len(danh_sach_duong_dan)
    mang_anh = np.empty((so_mau, KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT), dtype=np.uint8)
    for chi_so, duong_dan_anh in enumerate(danh_sach_duong_dan):
        with Image.open(duong_dan_anh) as anh:
            anh_xam = anh.convert("L")
            if anh_xam.size != (KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT):
                anh_xam = anh_xam.resize((KICH_THUOC_ANH_MAT, KICH_THUOC_ANH_MAT), Image.BILINEAR)
            mang_anh[chi_so] = np.asarray(anh_xam, dtype=np.uint8)
    return mang_anh


def doc_split_khuon_mat(duong_dan_csv, so_lop: int, thu_muc_cache=None, thu_muc_goc=None) -> dict:
    """Đọc dữ liệu ảnh mặt từ CSV (hỗ trợ cả cột chuỗi `pixels` lẫn cột đường dẫn ảnh `image_path`)."""
    duong_dan_csv = Path(duong_dan_csv)
    bang_df = pd.read_csv(duong_dan_csv)
    cot_nhan = "label" if "label" in bang_df.columns else "emotion"
    co_pixels = "pixels" in bang_df.columns
    co_image_path = "image_path" in bang_df.columns
    if cot_nhan not in bang_df.columns or (not co_pixels and not co_image_path):
        raise ValueError(
            f"{duong_dan_csv.name} cần cột label (hoặc emotion) và pixels hoặc image_path, có: {list(bang_df.columns)}"
        )
    bang_df = bang_df[bang_df[cot_nhan] < so_lop].reset_index(drop=True)
    nhan_cache = f"faceimgc{so_lop}" if co_image_path else f"facepixc{so_lop}"
    file_cache = _duong_dan_cache(thu_muc_cache, nhan_cache, duong_dan_csv)
    mang_anh = None
    if file_cache is not None and file_cache.exists():
        mang_anh = np.load(file_cache)
        if len(mang_anh) != len(bang_df):
            mang_anh = None
    if mang_anh is None:
        if co_image_path:
            goc = Path(thu_muc_goc) if thu_muc_goc is not None else duong_dan_csv.parents[2]
            danh_sach_anh = giai_quyet_duong_dan(goc, bang_df["image_path"].tolist())
            mang_anh = _doc_anh_tu_duong_dan(danh_sach_anh)
        else:
            mang_anh = _phan_tich_chuoi_pixel(bang_df["pixels"])
        if file_cache is not None:
            np.save(file_cache, mang_anh)
    mang_nhan = bang_df[cot_nhan].to_numpy(dtype=np.int64)
    return {"images": mang_anh, "labels": mang_nhan, "meta": None}


# ----------------------------------------------------------------- nhánh giọng nói
def doc_split_giong_noi(duong_dan_csv, thu_muc_goc, so_lop: int, thu_muc_cache=None) -> dict:
    """Đọc dữ liệu phổ Mel 128x128 từ các file .npy được liệt kê trong CSV (có lưu cache)."""
    duong_dan_csv = Path(duong_dan_csv)
    bang_df = pd.read_csv(duong_dan_csv)
    for ten_cot in ("mel_path", "label"):
        if ten_cot not in bang_df.columns:
            raise ValueError(f"{duong_dan_csv.name} thiếu cột {ten_cot}, có: {list(bang_df.columns)}")
    bang_df = bang_df[bang_df["label"] < so_lop].reset_index(drop=True)
    file_cache = _duong_dan_cache(thu_muc_cache, f"melc{so_lop}", duong_dan_csv)
    if file_cache is not None and file_cache.exists():
        mang_mel = np.load(file_cache)
        if len(mang_mel) != len(bang_df):
            mang_mel = None
    else:
        mang_mel = None
    if mang_mel is None:
        danh_sach_file = giai_quyet_duong_dan(thu_muc_goc, bang_df["mel_path"].tolist())
        mang_mel = np.empty((len(danh_sach_file), *KICH_THUOC_PHO_MEL), dtype=np.float16)
        for chi_so, duong_dan_npy in enumerate(danh_sach_file):
            pho = np.load(duong_dan_npy)
            if pho.shape != KICH_THUOC_PHO_MEL:
                raise ValueError(f"{duong_dan_npy} có shape {pho.shape}, cần {KICH_THUOC_PHO_MEL}")
            mang_mel[chi_so] = pho
        if file_cache is not None:
            np.save(file_cache, mang_mel)
    bang_meta = bang_df.drop(columns=["mel_path"])
    return {"images": None, "mels": mang_mel, "labels": bang_df["label"].to_numpy(dtype=np.int64), "meta": bang_meta}


# ----------------------------------------------------------------- thống kê & trọng số lớp
def tinh_trung_binh_do_lech_chuan(mang_du_lieu: np.ndarray, he_so_chia: float = 1.0, kich_thuoc_khoi: int = 1024):
    """Tính giá trị trung bình (mean) và độ lệch chuẩn (std) toàn cục theo từng khối để tiết kiệm RAM."""
    tong = 0.0
    tong_binh_phuong = 0.0
    tong_so_phan_tu = 0
    for vi_tri in range(0, len(mang_du_lieu), kich_thuoc_khoi):
        khoi = mang_du_lieu[vi_tri:vi_tri + kich_thuoc_khoi].astype(np.float64) / he_so_chia
        tong += khoi.sum()
        tong_binh_phuong += (khoi ** 2).sum()
        tong_so_phan_tu += khoi.size
    trung_binh = tong / tong_so_phan_tu
    phuong_sai = max(tong_binh_phuong / tong_so_phan_tu - trung_binh ** 2, 1e-12)
    return float(trung_binh), float(np.sqrt(phuong_sai))


def dem_so_mau_moi_lop(mang_nhan, so_lop: int) -> np.ndarray:
    """Đếm số lượng mẫu thuộc mỗi lớp từ 0 đến `so_lop - 1`."""
    return np.bincount(np.asarray(mang_nhan, dtype=np.int64), minlength=so_lop)[:so_lop]


def tinh_trong_so_lop(so_mau_moi_lop, che_do: str) -> np.ndarray:
    """Tính trọng số bù mất cân bằng lớp:
    - 'none': tất cả bằng 1
    - 'inv': tỷ lệ nghịch N / (K * n_c)
    - 'inv_sqrt': căn bậc hai của tỷ lệ nghịch, chuẩn hóa để trung bình trọng số bằng 1.
    """
    so_mau = np.maximum(np.asarray(so_mau_moi_lop, dtype=np.float64), 1.0)
    if che_do == "none":
        return np.ones_like(so_mau, dtype=np.float32)
    trong_so = so_mau.sum() / (len(so_mau) * so_mau)
    if che_do == "inv_sqrt":
        trong_so = np.sqrt(trong_so)
    trong_so = trong_so / trong_so.mean()
    return trong_so.astype(np.float32)


# Bí danh tiếng Anh giữ tương thích ngược
default_splits_dir = tim_thu_muc_splits
split_csv_path = duong_dan_csv_split
resolve_paths = giai_quyet_duong_dan
_cache_file = _duong_dan_cache
_parse_pixels = _phan_tich_chuoi_pixel
load_face_split = doc_split_khuon_mat
load_audio_split = doc_split_giong_noi
compute_stats = tinh_trung_binh_do_lech_chuan
class_counts = dem_so_mau_moi_lop
class_weights = tinh_trong_so_lop
