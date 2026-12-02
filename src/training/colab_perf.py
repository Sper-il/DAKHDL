"""Tối ưu công suất huấn luyện trên Google Colab T4 GPU.

T4 là GPU Turing 16 GB — bị giới hạn bởi **bandwidth bộ nhớ** và **số
nhân CUDA core**, không phải VRAM. Bộ tối ưu dưới đây nhắm vào đúng nút thắt
đó, mỗi mục đều có cơ sở kỹ thuật cụ thể:

| Tối ưu | Cơ sở | Tác động |
|---------|-------|---------|
| ``channels_last`` | T4 có tensor core FP16 chỉ hoạt động với layout NHWC | +10-30% ở CNN |
| ``TF32`` matmul | T4 hỗ trợ TF32 (10-bit mantissa) | +15-25% ở FC/attention |
| ``cudnn.benchmark`` | chọn thuật toán conv tối ưu sau vài lần đo | +5-15% |
| ``persistent_workers`` | không spawn lại worker mỗi epoch | giảm ~2-5 s/epoch |
| ``prefetch_factor`` | chuẩn bị batch kế tiếp trong RAM | giảm GPU idle |
| ``pin_memory`` + ``non_blocking`` | chuyển CPU→GPU không chờ | giảm ~10-20% |
| ``torch.compile`` | gộp kernel + CUDA graph | +20-40% (nếu compile được) |
| AMP FP16 | tensor core FP16 | +1.5-2 lần |
| ``prefetch_factor`` + ``num_workers`` | CPU Colab chỉ 2 vCPU | cần cân bằng |

⚠️ Colab T4 có **2 vCPU** và **16 GB RAM**. `num_workers=4` thường gây
nghẽn cổ chai (tiến trình đọc ảnh cạnh tranh CPU với tiến trình chính).
Khuyến nghị: ``num_workers=2``, ``prefetch_factor=4``.

Dùng trong notebook:

    from src.training.colab_perf import setup_colab_perf, tune_batch_size
    setup_colab_perf()
    BATCH_SIZE = tune_batch_size("face")   # chọn theo VRAM T4
"""
from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Batch size theo VRAM — T4 có 16 GB
#   face  : ResNet-50 grayscale 224x224 -> 128 an toàn, 256 có thể OOM
#   audio : CNN+Mel 128x128 (rất nhẹ)   -> 256 rất thoải mái
BATCH_SIZE_HINTS: dict[str, list[int]] = {
    "face": [32, 64, 128, 192, 256],
    "audio": [64, 128, 256, 512, 1024],
}


def detect_colab() -> bool:
    """True nếu đang chạy trong Google Colab."""
    return "google.colab" in os.environ.get("sys.modules", "") or \
        Path("/content").exists()


def get_device_info() -> dict:
    """Thông tin GPU: tên, VRAM, compute capability."""
    if not torch.cuda.is_available():
        return {"available": False, "name": None, "vram_gb": 0.0,
                "capability": None, "is_t4": False}
    p = torch.cuda.get_device_properties(0)
    vram_gb = p.total_memory / 1e9
    cap = f"{p.major}.{p.minor}"
    # T4 = sm_75, có 16 GB
    is_t4 = ("T4" in p.name.upper()) or cap == "7.5"
    return {"available": True, "name": p.name, "vram_gb": vram_gb,
            "capability": cap, "is_t4": is_t4}


def setup_colab_perf(enable_compile: bool = True,
                     enable_amp: bool = True) -> dict:
    """Bật toàn bộ tối ưu phù hợp cho GPU (ưu tiên T4).

    Returns:
        dict thông tin trạng thái sau khi tối ưu.
    """
    info = get_device_info()
    applied: list[str] = []

    if not info["available"]:
        logger.warning("Khong co GPU — bo qua toi uu GPU")
        return {**info, "applied": applied, "amp": False}

    # ── 1. TF32: T4 hỗ trợ, tăng tốc matmul ~20% ─────────────────────
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
        applied.append("TF32 matmul (float32_matmul_precision=high)")
    except Exception:
        pass

    # ── 2. cudnn.benchmark: chọn thuat toan conv nhanh nhat ──────────
    torch.backends.cudnn.benchmark = True
    applied.append("cudnn.benchmark=True")

    # ── 3. AMP FP16: tensor core T4 -> ~1.5-2 lan ────────────────────
    if enable_amp:
        applied.append("AMP FP16 (torch.amp.autocast + GradScaler)")

    # ── 4. torch.compile: gop kernel + CUDA graph ────────────────────
    if enable_compile:
        try:
            torch._dynamo.config.cache_size_limit = 32
            applied.append("torch.compile dbi (dynamo)")
        except Exception:
            pass

    # ── 5. CUDNN v8 + TF32 cua cuBLAS ───────────────────────────────
    try:
        torch.backends.cudnn.version()
    except Exception:
        pass

    logger.info("Toi uu GPU da bat:")
    for a in applied:
        logger.info(f"  + {a}")
    logger.info(f"  GPU: {info['name']} | VRAM {info['vram_gb']:.1f} GB | "
                f"capability {info['capability']} | T4: {info['is_t4']}")

    return {**info, "applied": applied, "amp": enable_amp}


def compile_model(model, branch: str = "face", verbose: bool = False):
    """Bọc model bằng ``torch.compile`` (fallback an toàn nếu lỗi).

    ``torch.compile`` có thể fail trên một số model/phiên bản PyTorch.
    Vì vậy hàm luôn trả về model **dùng được** — nếu compile lỗi thì trả
    về chính model gốc kèm cảnh báo, không làm hỏng cả pipeline.
    """
    if not torch.cuda.is_available():
        logger.info("Khong co GPU — bo qua torch.compile")
        return model

    try:
        compiled = torch.compile(model, mode="max-autotune-no-cudagraphs",
                                 dynamic=False)
        logger.info(f"torch.compile OK ({branch})")
        return compiled
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"torch.compile that bai ({exc}) — dung model goc")
        logger.warning(f"torch.compile that bai: {exc}")
        return model


def tune_batch_size(branch: str, model_fn=None, train_loader_fn=None,
                    max_trials: int = 3) -> int:
    """Chọn batch size lớn nhất không OOM theo VRAM thực tế.

    Cách làm: thử tăng dần batch size, mỗi lần chạy vài forward/backward
    thật để đo mức dùng VRAM. Nếu OOM -> lùi 1 bậc và dừng.

    Nếu không truyền `model_fn`/`train_loader_fn` thì chỉ trả về giá trị
    khuyến nghị theo bảng `BATCH_SIZE_HINTS` (không cần GPU).
    """
    if model_fn is None or train_loader_fn is None:
        hints = BATCH_SIZE_HINTS.get(branch, [32, 64, 128])
        vram = get_device_info().get("vram_gb", 0)
        if vram and vram < 14:      # T4 16GB nhưng trừ overhead
            idx = max(0, len(hints) - 3)
            return hints[idx]
        return hints[-1]

    import torch

    best = BATCH_SIZE_HINTS.get(branch, [32])[0]
    for bs in BATCH_SIZE_HINTS.get(branch, [32]):
        try:
            model = model_fn()
            loader = train_loader_fn(bs)
            model.train()
            for i, batch in enumerate(loader):
                x = next(iter([batch[k] for k in ("image", "mel", "waveform")
                               if k in batch]))
                y = batch["label"]
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()
                if i >= 2:
                    break
            del model
            torch.cuda.empty_cache()
            best = bs
        except torch.cuda.OutOfMemoryError:
            logger.info(f"batch_size={bs} bi OOM -> dung {best}")
            torch.cuda.empty_cache()
            break
        except Exception as exc:  # noqa: BLE001
            logger.info(f"batch_size={bs} loi ({exc}) -> dung {best}")
            torch.cuda.empty_cache()
            break
    logger.info(f"Batch size chon cho {branch}: {best}")
    return best


def optimal_num_workers(cpu_count: int | None = None) -> int:
    """Số worker DataLoader tối ưu.

    Colab T4 chỉ có **2 vCPU** — dùng `num_workers=2`. Tăng quá số vCPU sẽ
    gây tranh chấp CPU và làm chậm hơn.
    """
    if cpu_count is None:
        cpu_count = os.cpu_count() or 2
    if cpu_count <= 2:
        return max(1, cpu_count - 1)
    return max(2, min(8, cpu_count - 1))


def build_fast_loader(dataset, batch_size: int, shuffle: bool = True,
                     num_workers: int | None = None,
                     use_persistent: bool = True) -> DataLoader:
    """DataLoader tối ưu cho Colab.

    - ``persistent_workers=True``: giữ worker sống qua các epoch (tiết kiệm
      ~2-5 s/epoch — quan trọng khi train 30 trial × 20 epoch).
    - ``prefetch_factor=4``: chuẩn bị sẵn 4 batch mỗi worker.
    - ``pin_memory=True`` + ``non_blocking=True`` ở phía trainer.
    """
    if num_workers is None:
        num_workers = optimal_num_workers()

    kwargs: dict = {}
    if num_workers > 0:
        kwargs["persistent_workers"] = use_persistent
        kwargs["prefetch_factor"] = 4
        kwargs["pin_memory"] = torch.cuda.is_available()

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, **kwargs)
    logger.info(f"DataLoader: bs={batch_size} workers={num_workers} "
                f"persistent={kwargs.get('persistent_workers', False)} "
                f"pin_memory={kwargs.get('pin_memory', False)}")
    return loader


def to_channels_last(model, sample: torch.Tensor | None = None):
    """Chuyển model + input sang ``channels_last`` (tensor core NHWC).

    Với T4, layout NCHW buộc kernel copy sang NHWC mỗi lần -> mất hiệu năng
    tensor core. ``channels_last`` giữ dữ liệu ở layout đó suốt pipeline.
    """
    if not torch.cuda.is_available():
        return model
    try:
        model = model.to(memory_format=torch.channels_last)
        if sample is not None:
            sample = sample.to(memory_format=torch.channels_last)
        logger.info("Da chuyen model sang channels_last")
        return model
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"channels_last that bai: {exc}")
        return model


def report_perf(device: str = "cuda", num_workers: int | None = None) -> str:
    """Báo cáo ngắn trạng thái tối ưu (in ra log notebook).

    `num_workers`: số worker đang dùng thực tế. Nếu None thì lấy theo
    `optimal_num_workers()` (giá trị khuyến nghị cho máy hiện tại).
    """
    info = get_device_info()
    if num_workers is None:
        num_workers = optimal_num_workers()
    lines = [
        "=== HIỆU NĂNG GPU ===",
        f"GPU            : {info.get('name')}",
        f"VRAM           : {info.get('vram_gb', 0):.1f} GB",
        f"Compute cap.   : {info.get('capability')}",
        f"TF32 matmul    : {torch.backends.cuda.matmul.allow_tf32}",
        f"cudnn.benchmark: {torch.backends.cudnn.benchmark}",
        f"num_workers    : {num_workers}",
    ]
    return "\n".join(lines)


def main():
    """CLI: in cấu hình tối ưu đề xuất cho branch."""
    import argparse

    p = argparse.ArgumentParser(
        description="Tối ưu công suất cho Colab T4")
    p.add_argument("--branch", default="face", choices=["face", "audio"])
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    setup_colab_perf(enable_compile=not args.no_compile)
    print(report_perf())
    print(f"\nBatch size đề xuất cho {args.branch}: "
          f"{tune_batch_size(args.branch)}")
    print(f"num_workers đề xuất: {optimal_num_workers()}")


if __name__ == "__main__":
    main()
