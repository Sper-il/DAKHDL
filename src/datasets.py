"""Lớp Dataset PyTorch cho nhánh khuôn mặt và nhánh giọng nói + hàm dựng toàn bộ dữ liệu từ cấu hình."""
from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset

from . import data_utils as du


class TapDuLieuKhuonMat(Dataset):
    """Biến đổi ảnh xám 48x48 -> tensor [1, 48, 48], chuẩn hóa theo mean/std của tập train."""

    def __init__(self, mang_anh, mang_nhan, trung_binh, do_lech_chuan, la_tap_train=False, cau_hinh_aug=None,
                 train=None, aug=None):
        # Hỗ trợ truyền cả tên tham số tiếng Việt lẫn tiếng Anh (`train`, `aug`)
        if train is not None:
            la_tap_train = train
        if aug is not None:
            cau_hinh_aug = aug
        self.images, self.labels = mang_anh, mang_nhan
        self.mean, self.std, self.train = float(trung_binh), float(do_lech_chuan), bool(la_tap_train)
        cau_hinh_aug = cau_hinh_aug or {}
        danh_sach_bien_doi = []
        if self.train:
            if cau_hinh_aug.get("hflip", True):
                danh_sach_bien_doi.append(T.RandomHorizontalFlip())  # Lật ngang ngẫu nhiên (xác suất 50%)
            goc_xoay = float(cau_hinh_aug.get("rotation", 0))
            do_dich = float(cau_hinh_aug.get("translate", 0))
            if goc_xoay > 0 or do_dich > 0:
                danh_sach_bien_doi.append(
                    T.RandomAffine(degrees=goc_xoay, translate=(do_dich, do_dich) if do_dich > 0 else None)
                )
        self.geo = T.Compose(danh_sach_bien_doi) if danh_sach_bien_doi else None
        xac_suat_xoa = float(cau_hinh_aug.get("erasing", 0))
        self.erase = (T.RandomErasing(p=xac_suat_xoa, scale=(0.02, 0.15), value=0)
                      if (self.train and xac_suat_xoa > 0) else None)

    def __len__(self):
        # Phương thức chuẩn của PyTorch Dataset trả về tổng số mẫu
        return len(self.labels)

    def __getitem__(self, chi_so):
        # Phương thức chuẩn của PyTorch Dataset lấy mẫu thứ `chi_so`
        anh_tensor = torch.from_numpy(np.ascontiguousarray(self.images[chi_so])).float().div_(255.0).unsqueeze(0)
        if self.geo is not None:
            anh_tensor = self.geo(anh_tensor)
        anh_tensor = (anh_tensor - self.mean) / self.std
        if self.erase is not None:
            anh_tensor = self.erase(anh_tensor)
        return anh_tensor, int(self.labels[chi_so]), chi_so


class TapDuLieuGiongNoi(Dataset):
    """Biến đổi phổ Mel (dB) 128x128 -> tensor [1, 128, 128]; khi train áp dụng SpecAugment."""

    def __init__(self, mang_mel, mang_nhan, trung_binh, do_lech_chuan, la_tap_train=False, cau_hinh_aug=None,
                 train=None, aug=None):
        if train is not None:
            la_tap_train = train
        if aug is not None:
            cau_hinh_aug = aug
        self.mels, self.labels = mang_mel, mang_nhan
        self.mean, self.std, self.train = float(trung_binh), float(do_lech_chuan), bool(la_tap_train)
        cau_hinh_aug = cau_hinh_aug or {}
        self.freq_mask = int(cau_hinh_aug.get("freq_mask", 0))  # Số hàng tần số tối đa bị che trong 1 lần mask
        self.time_mask = int(cau_hinh_aug.get("time_mask", 0))  # Số cột thời gian tối đa bị che trong 1 lần mask
        self.n_masks = int(cau_hinh_aug.get("n_masks", 2))      # Số lần lặp che phổ

    def __len__(self):
        return len(self.labels)

    def _tang_cuong_pho_spec_augment(self, pho_mel):
        """Che ngẫu nhiên dải tần số và đoạn thời gian bằng giá trị 0.0 (tương đương mức năng lượng trung bình)."""
        so_hang, so_cot = pho_mel.shape
        for _ in range(self.n_masks):
            if self.freq_mask > 0:
                do_rong = int(torch.randint(0, self.freq_mask + 1, (1,)))
                vi_tri_dau = int(torch.randint(0, max(1, so_hang - do_rong + 1), (1,)))
                pho_mel[vi_tri_dau:vi_tri_dau + do_rong, :] = 0.0
            if self.time_mask > 0:
                do_rong = int(torch.randint(0, self.time_mask + 1, (1,)))
                vi_tri_dau = int(torch.randint(0, max(1, so_cot - do_rong + 1), (1,)))
                pho_mel[:, vi_tri_dau:vi_tri_dau + do_rong] = 0.0
        return pho_mel

    _spec_augment = _tang_cuong_pho_spec_augment  # Bí danh giữ tương thích ngược

    def __getitem__(self, chi_so):
        pho_tensor = torch.from_numpy(self.mels[chi_so].astype(np.float32))
        pho_tensor = (pho_tensor - self.mean) / self.std
        if self.train:
            pho_tensor = self._tang_cuong_pho_spec_augment(pho_tensor)
        return pho_tensor.unsqueeze(0), int(self.labels[chi_so]), chi_so


def dung_bo_du_lieu(cau_hinh: dict, log=print, stats=None, splits=("train", "val", "test")) -> dict:
    """Đọc CSV/npy, tính mean/std trên tập train (nếu chưa truyền `stats`), và dựng Dataset cho từng split."""
    nhanh = cau_hinh["branch"]
    so_lop = int(cau_hinh["num_classes"])
    thu_muc_goc = cau_hinh["data_root"]
    thu_muc_splits = cau_hinh.get("splits_dir") or du.tim_thu_muc_splits(thu_muc_goc)
    thu_muc_cache = cau_hinh.get("cache_dir")
    du_lieu_tho = {}
    for tap_chia in splits:
        duong_dan_csv = du.duong_dan_csv_split(thu_muc_splits, nhanh, tap_chia)
        log(f"Đọc {duong_dan_csv.name} ...")
        if nhanh == "face":
            du_lieu_tho[tap_chia] = du.doc_split_khuon_mat(duong_dan_csv, so_lop, thu_muc_cache, thu_muc_goc=thu_muc_goc)
        else:
            du_lieu_tho[tap_chia] = du.doc_split_giong_noi(duong_dan_csv, thu_muc_goc, so_lop, thu_muc_cache)
        so_mau_moi_lop = du.dem_so_mau_moi_lop(du_lieu_tho[tap_chia]["labels"], so_lop)
        log(f"  {tap_chia}: {len(du_lieu_tho[tap_chia]['labels'])} mẫu | số mẫu mỗi lớp = {so_mau_moi_lop.tolist()}")

    khoa_du_lieu = "images" if nhanh == "face" else "mels"
    if stats is None:
        if "train" not in du_lieu_tho:
            raise ValueError("Cần split train để tính mean/std (hoặc truyền stats)")
        he_so_chia = 255.0 if nhanh == "face" else 1.0
        trung_binh, do_lech_chuan = du.tinh_trung_binh_do_lech_chuan(
            du_lieu_tho["train"][khoa_du_lieu], he_so_chia=he_so_chia
        )
    else:
        trung_binh, do_lech_chuan = stats
    log(f"Chuẩn hóa: mean={trung_binh:.5f}, std={do_lech_chuan:.5f}")

    lop_dataset = TapDuLieuKhuonMat if nhanh == "face" else TapDuLieuGiongNoi
    cac_dataset = {}
    for tap_chia in du_lieu_tho:
        cac_dataset[tap_chia] = lop_dataset(
            du_lieu_tho[tap_chia][khoa_du_lieu],
            du_lieu_tho[tap_chia]["labels"],
            trung_binh,
            do_lech_chuan,
            la_tap_train=(tap_chia == "train"),
            cau_hinh_aug=cau_hinh.get("augment"),
        )
    return {
        "datasets": cac_dataset,
        "meta": {tap_chia: du_lieu_tho[tap_chia]["meta"] for tap_chia in du_lieu_tho},
        "labels": {tap_chia: du_lieu_tho[tap_chia]["labels"] for tap_chia in du_lieu_tho},
        "mean": trung_binh,
        "std": do_lech_chuan,
        "counts": {tap_chia: du.dem_so_mau_moi_lop(du_lieu_tho[tap_chia]["labels"], so_lop).tolist()
                   for tap_chia in du_lieu_tho},
    }


# Bí danh tiếng Anh giữ tương thích ngược
FaceDataset = TapDuLieuKhuonMat
AudioDataset = TapDuLieuGiongNoi
build_datasets = dung_bo_du_lieu
