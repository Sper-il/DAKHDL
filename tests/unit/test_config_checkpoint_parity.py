"""Kiểm tra **tính nhất quán** giữa file cấu hình, code dựng model và checkpoint đã train.

Bối cảnh (2026-12-04, D-18): đã phát hiện 3 lệch lạ:
  1. `src/training/__main__.py` không truyền `input_size` → nhánh mặt luôn train 48x48
     trong khi checkpoint cần 96x96.
  2. `configs/model_config.yaml` để `dropout: 0.3` cho audio trong khi checkpoint dùng `0.45`.
  3. `configs/audio.yaml` để SpecAugment `16/24` trong khi checkpoint dùng `24/32`.

Các test ở đây chốt lại: **config phải khớp checkpoint**, và **code dựng model phải
dùng đúng giá trị từ config** (không hard-code sai).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Checkpoint đã train — giá trị kỳ vọng là nguồn sự thật
CHECKPOINTS = {
    "face": "results/runs/20261202-055803/best.pt",
    "audio": "results/runs/20261117-063812/best.pt",
}

# Cấu hình mà checkpoint dùng để train
CHECKPOINT_EXPECTED = {
    "face": {
        "model": {"input_size": 96, "dropout": 0.35, "pretrained": True, "remove_maxpool": False},
        "train": {"epochs": 20, "batch_size": 128, "lr": 0.0001,
                  "weight_decay": 0.0005, "class_weight": "none"},
    },
    "audio": {
        "model": {"dropout": 0.45},
        "train": {"epochs": 60, "batch_size": 64, "lr": 0.001,
                  "weight_decay": 0.001, "class_weight": "inv_sqrt"},
        "augment": {"freq_mask": 24, "time_mask": 32, "n_masks": 2},
    },
}


def _nap_yaml(duong_dan: str) -> dict:
    return yaml.safe_load((REPO_ROOT / duong_dan).read_text(encoding="utf-8"))


def _nap_checkpoint(duong_dan: str) -> dict:
    import torch
    ck = REPO_ROOT / duong_dan
    if not ck.is_file():
        pytest.skip(f"Không có checkpoint {duong_dan} (chạy trên máy có dữ liệu train)")
    return torch.load(ck, map_location="cpu", weights_only=False)


class TestConfigKhopCheckpoint:
    @pytest.mark.parametrize("nhanh", ["face", "audio"])
    def test_cfg_trong_checkpoint_khop_ky_vong(self, nhanh):
        """Giá trị lưu trong checkpoint phải đúng như kỳ vọng đã ghi nhận."""
        ck = _nap_checkpoint(CHECKPOINTS[nhanh])
        cfg = ck["cfg"]
        for nhom, khoa in CHECKPOINT_EXPECTED[nhanh].items():
            for ten, gia_tri in khoa.items():
                assert cfg[nhom][ten] == gia_tri, (
                    f"{nhanh}.{nhom}.{ten}: checkpoint có {cfg[nhom][ten]!r}, "
                    f"kỳ vọng {gia_tri!r}"
                )

    @pytest.mark.parametrize("nhanh", ["face", "audio"])
    def test_file_config_khop_checkpoint(self, nhanh):
        """`configs/<nhanh>.yaml` phải khai báo đúng giá trị checkpoint dùng."""
        ck = _nap_checkpoint(CHECKPOINTS[nhanh])
        cfg_ck = ck["cfg"]
        cau_hinh = _nap_yaml(f"configs/{nhanh}.yaml")

        # Nhánh mặt
        if "model" in cau_hinh:
            for ten in ("input_size", "dropout", "pretrained", "remove_maxpool"):
                if ten in cau_hinh["model"]:
                    assert cau_hinh["model"][ten] == cfg_ck["model"][ten], (
                        f"configs/{nhanh}.yaml: model.{ten} = {cau_hinh['model'][ten]!r} "
                        f"nhưng checkpoint dùng {cfg_ck['model'][ten]!r}"
                    )
        # Hyperparameter train
        for ten in ("epochs", "batch_size", "lr", "weight_decay", "class_weight"):
            if ten in cau_hinh.get("train", {}):
                assert cau_hinh["train"][ten] == cfg_ck["train"][ten], (
                    f"configs/{nhanh}.yaml: train.{ten} = {cau_hinh['train'][ten]!r} "
                    f"nhưng checkpoint dùng {cfg_ck['train'][ten]!r}"
                )
        # SpecAugment
        for ten in ("freq_mask", "time_mask", "n_masks"):
            if ten in cau_hinh.get("augment", {}):
                assert cau_hinh["augment"][ten] == cfg_ck["augment"][ten], (
                    f"configs/{nhanh}.yaml: augment.{ten} = {cau_hinh['augment'][ten]!r} "
                    f"nhưng checkpoint dùng {cfg_ck['augment'][ten]!r}"
                )


class TestModelConfigKhopCheckpoint:
    def test_model_config_yaml_khop_checkpoint(self):
        """`configs/model_config.yaml` phải khai báo đúng `input_size` / `dropout`."""
        ck_face = _nap_checkpoint(CHECKPOINTS["face"])
        ck_audio = _nap_checkpoint(CHECKPOINTS["audio"])
        cau_hinh = _nap_yaml("configs/model_config.yaml")

        assert cau_hinh["face"]["input_size"] == ck_face["cfg"]["model"]["input_size"]
        assert cau_hinh["face"]["dropout"] == ck_face["cfg"]["model"]["dropout"]
        assert cau_hinh["face"]["num_classes"] == ck_face["num_classes"]
        assert cau_hinh["audio"]["dropout"] == ck_audio["cfg"]["model"]["dropout"]
        assert cau_hinh["audio"]["num_classes"] == ck_audio["num_classes"]

    def test_build_model_dung_dung_gia_tri_tu_config(self):
        """`build_model` với tham số từ config phải nạp được state_dict của checkpoint."""
        import torch

        from src.models.architecture import build_model

        for nhanh in ("face", "audio"):
            ck = _nap_checkpoint(CHECKPOINTS[nhanh])
            cfg = ck["cfg"]
            mo_hinh = build_model(
                nhanh,
                num_classes=ck["num_classes"],
                pretrained=False,
                dropout=cfg["model"]["dropout"],
                input_size=cfg["model"]["input_size"],
            )
            ket_qua = mo_hinh.load_state_dict(ck["model"], strict=False)
            assert len(ket_qua.missing_keys) == 0, f"{nhanh}: thiếu {ket_qua.missing_keys}"
            assert len(ket_qua.unexpected_keys) == 0, f"{nhanh}: thừa {ket_qua.unexpected_keys}"

    def test_dung_mo_hinh_dung_cau_hinh(self):
        """`dung_mo_hinh` (dựng từ dict cấu hình) phải cho cùng kiến trúc."""
        import torch

        from src.config_runtime import gop_sau, CAU_HINH_MAC_DINH
        from src.models.architectures import dung_mo_hinh

        for nhanh in ("face", "audio"):
            ck = _nap_checkpoint(CHECKPOINTS[nhanh])
            cfg_ck = ck["cfg"]
            cau_hinh = gop_sau(CAU_HINH_MAC_DINH, {
                "branch": nhanh,
                "num_classes": ck["num_classes"],
                "model": cfg_ck["model"],
            })
            mo_hinh = dung_mo_hinh(cau_hinh)
            ket_qua = mo_hinh.load_state_dict(ck["model"], strict=False)
            assert len(ket_qua.missing_keys) == 0, f"{nhanh}: thiếu {ket_qua.missing_keys}"
            assert len(ket_qua.unexpected_keys) == 0, f"{nhanh}: thừa {ket_qua.unexpected_keys}"


class TestKhongCoHardCodeSai:
    def test_training_main_truyen_input_size_va_dropout(self):
        """`src/training/__main__.py` phải truyền `input_size` và `dropout` vào build_model."""
        nguon = (REPO_ROOT / "src/training/__main__.py").read_text(encoding="utf-8")
        assert "input_size=" in nguon, (
            "`build_model` trong src/training/__main__.py phải truyền `input_size=` "
            "— nếu thiếu, nhánh mặt luôn dùng 48x48 (lỗi 2026-12-04)"
        )
        assert "dropout=" in nguon, (
            "`build_model` trong src/training/__main__.py phải truyền `dropout=`"
        )

    def test_khong_con_default_48_trong_duong_huan_luyen(self):
        """Không được dựng FaceCNN mặc định 48x48 ở đường dựng model cho huấn luyện."""
        import ast

        for rel in ("src/training/__main__.py", "src/models/architecture.py"):
            nguon = (REPO_ROOT / rel).read_text(encoding="utf-8")
            cay = ast.parse(nguon)
            for node in ast.walk(cay):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id == "FaceCNN":
                        ten = [kw.arg for kw in node.keywords]
                        assert "input_size" in ten, (
                            f"{rel}: FaceCNN(...) phải truyền `input_size=` tường minh"
                        )
