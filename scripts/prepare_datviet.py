#!/usr/bin/env python
"""Chuyển đổi DataViet/Dataset_clean (.wav 16kHz) sang Mel-Spectrogram 128x128 (.npy)
và tạo splits CSV chuẩn cho Model-face-audio-test (4 lớp: angry, happy, sad, neutral).

Cách dùng:
    python scripts/prepare_datviet.py --src DataViet/Dataset_clean --out data_datviet
"""
import argparse
import csv
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

TAN_SO_LAY_MAU = 16000
KICH_THUOC_PHO_MEL = 128
ANH_XA_NHAN_4_LOP = {"angry": 0, "happy": 1, "sad": 2, "neutral": 3}

SAMPLE_RATE = TAN_SO_LAY_MAU
MEL_SIZE = KICH_THUOC_PHO_MEL
LABEL_MAP = ANH_XA_NHAN_4_LOP


def doc_file_wav_float32(duong_dan_wav: Path) -> tuple[np.ndarray, int]:
    """Đọc file WAV (PCM_16, PCM_24, PCM_32, IEEE_FLOAT) thành mảng sóng âm float32 [-1, 1] và tần số lấy mẫu."""
    du_lieu_byte = duong_dan_wav.read_bytes()
    if len(du_lieu_byte) < 12 or du_lieu_byte[:4] != b"RIFF" or du_lieu_byte[8:12] != b"WAVE":
        raise ValueError(f"Không phải file WAV hợp lệ: {duong_dan_wav}")

    vi_tri = 12
    ma_dinh_dang = so_kenh = tan_so = so_bit = None
    byte_am_thanh = None
    while vi_tri + 8 <= len(du_lieu_byte):
        ten_chunk = du_lieu_byte[vi_tri:vi_tri + 4]
        kich_thuoc_chunk = struct.unpack_from("<I", du_lieu_byte, vi_tri + 4)[0]
        noi_dung_chunk = du_lieu_byte[vi_tri + 8:vi_tri + 8 + kich_thuoc_chunk]
        if ten_chunk == b"fmt ":
            ma_dinh_dang, so_kenh, tan_so, _, _, so_bit = struct.unpack_from("<HHIIHH", noi_dung_chunk, 0)
            if ma_dinh_dang == 0xFFFE and len(noi_dung_chunk) >= 26:
                ma_dinh_dang = struct.unpack_from("<H", noi_dung_chunk, 24)[0]
        elif ten_chunk == b"data":
            byte_am_thanh = noi_dung_chunk
            break
        vi_tri += 8 + kich_thuoc_chunk + (kich_thuoc_chunk & 1)

    if ma_dinh_dang is None or byte_am_thanh is None:
        raise ValueError(f"Thiếu chunk fmt/data trong {duong_dan_wav}")

    if ma_dinh_dang == 3 and so_bit == 32:
        mang_song = np.frombuffer(byte_am_thanh, dtype="<f4").astype(np.float32)
    elif ma_dinh_dang == 1 and so_bit == 16:
        mang_song = np.frombuffer(byte_am_thanh, dtype="<i2").astype(np.float32) / 32768.0
    elif ma_dinh_dang == 1 and so_bit == 32:
        mang_song = np.frombuffer(byte_am_thanh, dtype="<i4").astype(np.float32) / 2147483648.0
    elif ma_dinh_dang == 1 and so_bit == 24:
        mang_byte = np.frombuffer(byte_am_thanh, dtype=np.uint8).reshape(-1, 3)
        so_nguyen_co_dau = (
            mang_byte[:, 0].astype(np.int32)
            | (mang_byte[:, 1].astype(np.int32) << 8)
            | (mang_byte[:, 2].astype(np.int32) << 16)
        )
        so_nguyen_co_dau = np.where(so_nguyen_co_dau & 0x800000, so_nguyen_co_dau - 0x1000000, so_nguyen_co_dau)
        mang_song = so_nguyen_co_dau.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Định dạng WAV chưa hỗ trợ (fmt={ma_dinh_dang}, bits={so_bit}): {duong_dan_wav}")

    if so_kenh > 1:
        mang_song = mang_song[: (len(mang_song) // so_kenh) * so_kenh].reshape(-1, so_kenh).mean(axis=1)
    return mang_song, tan_so


def chuyen_wav_sang_mel128(mang_song: np.ndarray, tan_so: int, bo_bien_doi_mel, bo_doi_db) -> np.ndarray:
    """Chuyển sóng âm 1D sang phổ Mel-Spectrogram 2D kích thước 128x128 (thang dB, float16)."""
    tensor_song = torch.from_numpy(mang_song).float()
    if tan_so != TAN_SO_LAY_MAU:
        do_dai_moi = max(1, int(round(len(mang_song) * TAN_SO_LAY_MAU / tan_so)))
        tensor_song = F.interpolate(
            tensor_song.view(1, 1, -1), size=do_dai_moi, mode="linear", align_corners=False
        ).view(-1)
    pho_mel = bo_doi_db(bo_bien_doi_mel(tensor_song.unsqueeze(0)))
    if pho_mel.shape[-1] != KICH_THUOC_PHO_MEL:
        pho_mel = F.interpolate(
            pho_mel.unsqueeze(0), size=(KICH_THUOC_PHO_MEL, KICH_THUOC_PHO_MEL), mode="bilinear", align_corners=False
        ).squeeze(0)
    return pho_mel.squeeze(0).numpy().astype(np.float16)


def chia_train_val_theo_nhom(danh_sach_mau: list[dict], ty_le_val: float, hat_giong: int) -> tuple[list[dict], list[dict]]:
    """Chia tập Train -> train/val theo nhóm (gender, region, emotion, orig_id) để chống rò rỉ dữ liệu."""
    bo_ngau_nhien = np.random.default_rng(hat_giong)
    nhom_phan_tang = defaultdict(lambda: defaultdict(list))
    for mau in danh_sach_mau:
        khoa_tang = (mau["gender"], mau["region"], mau["emotion"])
        nhom_phan_tang[khoa_tang][mau["orig_id"]].append(mau)

    tap_train, tap_val = [], []
    for khoa_tang in sorted(nhom_phan_tang):
        danh_sach_id_goc = list(nhom_phan_tang[khoa_tang].keys())
        bo_ngau_nhien.shuffle(danh_sach_id_goc)
        so_nhom_val = max(1, int(round(len(danh_sach_id_goc) * ty_le_val)))
        tap_id_val = set(danh_sach_id_goc[:so_nhom_val])
        for id_goc, cac_ban_ghi in nhom_phan_tang[khoa_tang].items():
            (tap_val if id_goc in tap_id_val else tap_train).extend(cac_ban_ghi)
    return tap_train, tap_val


def chuan_bi_du_lieu_datviet():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bo_phan_tich.add_argument("--src", default="DataViet/Dataset_clean", help="Thư mục Dataset_clean đầu vào")
    bo_phan_tich.add_argument("--out", default="data_datviet", help="Thư mục đầu ra (chứa data/splits & data/processed)")
    bo_phan_tich.add_argument("--val-ratio", type=float, default=0.2, help="Tỷ lệ tách val từ Train (mặc định 0.2)")
    bo_phan_tich.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên")
    tham_so = bo_phan_tich.parse_args()

    thu_muc_nguon = Path(tham_so.src)
    file_manifest = thu_muc_nguon / "manifest.csv"
    if not file_manifest.is_file():
        raise FileNotFoundError(f"Không thấy {file_manifest}")

    danh_sach_train_tho, danh_sach_test_tho = [], []
    with open(file_manifest, newline="", encoding="utf-8-sig") as tep_csv:
        for dong in csv.DictReader(tep_csv):
            if str(dong.get("dropped", "")).lower() == "true":
                continue
            duong_dan_tuong_doi = dong["rel_path"].replace("\\", "/")
            duong_dan_wav = thu_muc_nguon / duong_dan_tuong_doi
            if not duong_dan_wav.is_file():
                raise FileNotFoundError(f"Thiếu file âm thanh: {duong_dan_wav}")
            ten_cam_xuc = dong["emotion"].strip().lower()
            if ten_cam_xuc not in ANH_XA_NHAN_4_LOP:
                continue
            ban_ghi = {
                "wav_path": duong_dan_wav,
                "stem": duong_dan_wav.stem,
                "gender": dong["gender"].strip(),
                "region": dong["region"].strip(),
                "emotion": ten_cam_xuc,
                "label": ANH_XA_NHAN_4_LOP[ten_cam_xuc],
                "orig_id": dong["orig_id"].strip(),
            }
            if dong["split"].strip().lower() == "train":
                danh_sach_train_tho.append(ban_ghi)
            else:
                danh_sach_test_tho.append(ban_ghi)

    dong_train, dong_val = chia_train_val_theo_nhom(danh_sach_train_tho, tham_so.val_ratio, tham_so.seed)
    cac_tap_chia = {"train": dong_train, "val": dong_val, "test": danh_sach_test_tho}

    thu_muc_xuat = Path(tham_so.out)
    thu_muc_splits = thu_muc_xuat / "data" / "splits"
    thu_muc_splits.mkdir(parents=True, exist_ok=True)

    bo_bien_doi_mel = T.MelSpectrogram(sample_rate=TAN_SO_LAY_MAU, n_fft=1024, hop_length=512, n_mels=KICH_THUOC_PHO_MEL)
    bo_doi_db = T.AmplitudeToDB(stype="power", top_db=80)

    for ten_tap, danh_sach_muc in cac_tap_chia.items():
        thu_muc_mel = thu_muc_xuat / "data" / "processed" / "audio" / ten_tap
        thu_muc_mel.mkdir(parents=True, exist_ok=True)
        duong_dan_csv = thu_muc_splits / f"audio_{ten_tap}_proc.csv"
        with open(duong_dan_csv, "w", newline="", encoding="utf-8") as tep_out:
            bo_ghi = csv.writer(tep_out, lineterminator="\n")
            bo_ghi.writerow(["mel_path", "label", "speaker", "source", "emotion_name"])
            for stt, muc in enumerate(danh_sach_muc, 1):
                mang_song, tan_so = doc_file_wav_float32(muc["wav_path"])
                pho_mel = chuyen_wav_sang_mel128(mang_song, tan_so, bo_bien_doi_mel, bo_doi_db)
                ten_file_npy = f"{muc['stem']}.npy"
                np.save(thu_muc_mel / ten_file_npy, pho_mel)
                duong_dan_mel_tuong_doi = f"data/processed/audio/{ten_tap}/{ten_file_npy}"
                ma_nguoi_noi = f"{muc['gender']}_{muc['region']}_{muc['orig_id']}"
                nguon_du_lieu = f"datviet_{muc['region']}"
                bo_ghi.writerow([duong_dan_mel_tuong_doi, muc["label"], ma_nguoi_noi, nguon_du_lieu, muc["emotion"]])
                if stt % 2000 == 0:
                    print(f"  [{ten_tap}] đã xử lý {stt}/{len(danh_sach_muc)}...")
        print(f"Xong {ten_tap}: {len(danh_sach_muc)} mẫu -> {duong_dan_csv}")


# Bí danh tiếng Anh giữ tương thích ngược
read_wav_float32 = doc_file_wav_float32
wav_to_mel128 = chuyen_wav_sang_mel128
split_train_val = chia_train_val_theo_nhom
main = chuan_bi_du_lieu_datviet

if __name__ == "__main__":
    chuan_bi_du_lieu_datviet()
