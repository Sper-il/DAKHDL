#!/usr/bin/env python
"""Chuẩn bị splits CSV cho bộ dữ liệu mới `data.7z` (face_10k 10 lớp + audio_wav_10k).

Sau khi giải nén `data_moi.7z` vào `/content/data_10k` trên Colab:
    python scripts/prepare_data10k.py --root /content/data_10k
    # Nếu muốn chuyển đổi luôn nhánh audio_wav_10k sang Mel 128x128:
    python scripts/prepare_data10k.py --root /content/data_10k --include-audio
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def tao_splits_khuon_mat(thu_muc_goc: Path, thu_muc_splits: Path):
    """Quét `data/processed/face_10k/{train,val,test}/{00_angry..09_excited}/*.png` -> `face_{split}.csv`."""
    thu_muc_face = thu_muc_goc / "data" / "processed" / "face_10k"
    if not thu_muc_face.is_dir():
        print(f"[Bỏ qua Face] Không thấy {thu_muc_face}")
        return

    for ten_tap in ("train", "val", "test"):
        thu_muc_tap = thu_muc_face / ten_tap
        if not thu_muc_tap.is_dir():
            continue
        cac_dong = []
        dem_lop = Counter()
        for thu_muc_lop in sorted(thu_muc_tap.iterdir()):
            if not thu_muc_lop.is_dir():
                continue
            nhan = int(thu_muc_lop.name.split("_", 1)[0])
            for file_anh in sorted(thu_muc_lop.glob("*.png")):
                duong_dan_tuong_doi = file_anh.relative_to(thu_muc_goc).as_posix()
                cac_dong.append([duong_dan_tuong_doi, nhan])
                dem_lop[nhan] += 1

        file_csv = thu_muc_splits / f"face_{ten_tap}.csv"
        with open(file_csv, "w", newline="", encoding="utf-8") as tep:
            bo_ghi = csv.writer(tep, lineterminator="\n")
            bo_ghi.writerow(["image_path", "label"])
            bo_ghi.writerows(cac_dong)
        tom_tat = ", ".join(f"{k}:{dem_lop[k]}" for k in sorted(dem_lop))
        print(f"[Face {ten_tap:<5}] {len(cac_dong):>6} ảnh ({len(dem_lop)} lớp) -> {file_csv} | {tom_tat}")


def tao_splits_giong_noi(thu_muc_goc: Path, thu_muc_splits: Path, hat_giong: int = 42):
    """Chuyển `data/processed/audio_wav_10k/{train,val}/*.wav` sang Mel 128x128 (.npy) + CSV.
    Tự động tách 50/50 tập `val` thành `val` và `test` nếu chưa có thư mục `test`.
    """
    import torch
    import torchaudio.transforms as T
    from scripts.prepare_datviet import doc_file_wav_float32, chuyen_wav_sang_mel128, TAN_SO_LAY_MAU, KICH_THUOC_PHO_MEL

    thu_muc_audio = thu_muc_goc / "data" / "processed" / "audio_wav_10k"
    if not thu_muc_audio.is_dir():
        print(f"[Bỏ qua Audio] Không thấy {thu_muc_audio}")
        return

    bo_bien_doi_mel = T.MelSpectrogram(sample_rate=TAN_SO_LAY_MAU, n_fft=1024, hop_length=512, n_mels=KICH_THUOC_PHO_MEL)
    bo_doi_db = T.AmplitudeToDB(stype="power", top_db=80)

    def quet_wav(thu_muc_tap: Path):
        ket_qua = []
        for file_wav in sorted(thu_muc_tap.glob("*.wav")):
            phan = file_wav.stem.split("_")
            nhan = int(phan[1])
            ket_qua.append((file_wav, nhan))
        return ket_qua

    ds_train = quet_wav(thu_muc_audio / "train") if (thu_muc_audio / "train").is_dir() else []
    ds_val_goc = quet_wav(thu_muc_audio / "val") if (thu_muc_audio / "val").is_dir() else []
    if (thu_muc_audio / "test").is_dir():
        ds_val = ds_val_goc
        ds_test = quet_wav(thu_muc_audio / "test")
    else:
        # Tách phân tầng 50/50 từ val để có cả val và test cho pipeline đánh giá
        bo_ngau_nhien = np.random.default_rng(hat_giong)
        theo_lop = {}
        for muc in ds_val_goc:
            theo_lop.setdefault(muc[1], []).append(muc)
        ds_val, ds_test = [], []
        for lop in sorted(theo_lop):
            nhom = theo_lop[lop]
            chi_so = bo_ngau_nhien.permutation(len(nhom))
            giua = len(nhom) // 2
            ds_val.extend(nhom[i] for i in chi_so[:giua])
            ds_test.extend(nhom[i] for i in chi_so[giua:])

    for ten_tap, danh_sach in (("train", ds_train), ("val", ds_val), ("test", ds_test)):
        thu_muc_mel = thu_muc_goc / "data" / "processed" / "audio" / ten_tap
        thu_muc_mel.mkdir(parents=True, exist_ok=True)
        file_csv = thu_muc_splits / f"audio_{ten_tap}_proc.csv"
        dem_lop = Counter()
        with open(file_csv, "w", newline="", encoding="utf-8") as tep:
            bo_ghi = csv.writer(tep, lineterminator="\n")
            bo_ghi.writerow(["mel_path", "label", "speaker", "source"])
            for stt, (file_wav, nhan) in enumerate(danh_sach, 1):
                mang_song, tan_so = doc_file_wav_float32(file_wav)
                pho_mel = chuyen_wav_sang_mel128(mang_song, tan_so, bo_bien_doi_mel, bo_doi_db)
                ten_npy = f"{file_wav.stem}.npy"
                np.save(thu_muc_mel / ten_npy, pho_mel)
                bo_ghi.writerow([f"data/processed/audio/{ten_tap}/{ten_npy}", nhan, file_wav.stem, "audio_10k"])
                dem_lop[nhan] += 1
                if stt % 5000 == 0:
                    print(f"  [Audio {ten_tap}] đã xử lý {stt}/{len(danh_sach)}...")
        tom_tat = ", ".join(f"{k}:{dem_lop[k]}" for k in sorted(dem_lop))
        print(f"[Audio {ten_tap:<5}] {len(danh_sach):>6} mẫu ({len(dem_lop)} lớp) -> {file_csv} | {tom_tat}")
        lop_thieu = [k for k in range(10) if dem_lop[k] == 0]
        if lop_thieu:
            print(f"  [CẢNH BÁO] Tập Audio {ten_tap} đang THIẾU hoàn toàn các nhãn: {lop_thieu}!")


def main():
    bo_phan_tich = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bo_phan_tich.add_argument("--root", required=True, help="Thư mục giải nén data_moi.7z (chứa thư mục data/)")
    bo_phan_tich.add_argument("--include-audio", action="store_true", help="Chuyển đổi thêm audio_wav_10k sang Mel 128x128")
    bo_phan_tich.add_argument("--seed", type=int, default=42)
    tham_so = bo_phan_tich.parse_args()

    thu_muc_goc = Path(tham_so.root)
    thu_muc_splits = thu_muc_goc / "data" / "splits"
    thu_muc_splits.mkdir(parents=True, exist_ok=True)

    tao_splits_khuon_mat(thu_muc_goc, thu_muc_splits)
    if tham_so.include_audio:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        tao_splits_giong_noi(thu_muc_goc, thu_muc_splits, hat_giong=tham_so.seed)


if __name__ == "__main__":
    main()
