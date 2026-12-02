"""Đo & tối ưu công suất huấn luyện trên Google Colab T4.

Chạy trong notebook Colab (sau khi bật GPU T4):

    !python scripts/colab_perf_check.py --branch face
    !python scripts/colab_perf_check.py --branch audio

Script này:
  1. In thông tin GPU (tên, VRAM, compute capability).
  2. Benchmark thô: forward / forward+backward trên batch size tăng dần,
     đo thời gian và mức dùng VRAM, dừng trước khi OOM.
  3. So sánh NCHP vs channels_last để đo lợi ích tensor core.
  4. So sánh FP32 vs AMP FP16.
  5. Đo chi phí `torch.compile` (compile bao lâu, lợi ích bao nhiêu).
  6. Đo overhead của DataLoader (num_workers 0/2/4).
  7. In ra khuyến nghị cuối cùng (batch size, num_workers, bật flag nào).

Không sửa file nào; chỉ đo và in khuyến nghị.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def _vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1e6


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def info_gpu() -> None:
    print("=" * 66)
    print("THÔNG TIN GPU")
    print("=" * 66)
    if not torch.cuda.is_available():
        print("❌ KHÔNG CÓ GPU — hãy bật: "
              "Runtime → Change runtime type → T4 GPU")
        return
    p = torch.cuda.get_device_properties(0)
    print(f"  Tên GPU     : {p.name}")
    print(f"  VRAM        : {p.total_memory/1e9:.1f} GB")
    print(f"  CUDA cap.   : sm_{p.major}{p.minor}")
    print(f"  CUDA runtime: {torch.version.cuda}")
    print(f"  PyTorch     : {torch.__version__}")
    print(f"  TF32 matmul : {torch.backends.cuda.matmul.allow_tf32}")


def build_model(branch: str, variant: str | None = None):
    from src.models.architecture import build_model as _bm

    variant = variant or ("resnet50_gray" if branch == "face"
                          else "cnn_mel_4blocks")
    return _bm(branch, variant=variant, num_classes=10, pretrained=False)


def dummy_input(branch: str, bs: int):
    if branch == "face":
        return torch.randn(bs, 3, 224, 224)
    return torch.randn(bs, 1, 128, 128)


def bench_batch(branch: str, batches: list[int], amp: bool,
                channels_last: bool) -> list[dict]:
    """Đo forward+backward cho từng batch size, dừng khi OOM."""
    rows: list[dict] = []
    model = build_model(branch).cuda()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    lossf = torch.nn.CrossEntropyLoss()

    for bs in batches:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x = dummy_input(branch, bs).cuda()
            y = torch.randint(0, 10, (bs,)).cuda()
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)

            # warmup (cudnn.benchmark cần vài lần để chọn thuật toán)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp,
                                        dtype=torch.float16):
                    loss = lossf(model(x), y)
                loss.backward()
                opt.step()
            _sync()

            n_iter = 8
            t0 = time.perf_counter()
            for _ in range(n_iter):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp,
                                        dtype=torch.float16):
                    loss = lossf(model(x), y)
                loss.backward()
                opt.step()
            _sync()
            dt = (time.perf_counter() - t0) / n_iter

            peak = torch.cuda.max_memory_allocated() / 1e9
            ips = bs / dt
            rows.append({"bs": bs, "sec_per_step": dt, "img_per_s": ips,
                         "peak_vram_gb": peak, "amp": amp,
                         "channels_last": channels_last})
            print(f"  bs={bs:>4}  {dt*1000:>7.1f} ms/step  "
                  f"{ips:>8.1f} mẫu/s  VRAM peak {peak:>5.2f} GB")
            del x, y
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs:>4}  ❌ OOM — dừng")
            torch.cuda.empty_cache()
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  bs={bs:>4}  ❌ lỗi: {exc}")
            break

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_dataloader(branch: str, bs: int) -> list[dict]:
    """Đo overhead DataLoader với các num_workers khác nhau."""
    print("\n" + "=" * 66)
    print("DATALOADER — overhead đọc dữ liệu (số ảnh/giây)")
    print("=" * 66)

    csv = ("data/splits/face_hq_train.csv" if branch == "face"
           else "data/splits/audio_wav_hq_train.csv")
    if not (REPO / csv).exists():
        print(f"  ⚠️ Không có {csv} — bỏ qua benchmark dataloader")
        return []

    from src.data.dataloaders import build_audio_loader, build_face_loader
    from src.data.transforms import build_train_face_transform

    rows = []
    for nw in (0, 2, 4):
        try:
            if branch == "face":
                loader = build_face_loader(str(REPO / csv), batch_size=bs,
                                           shuffle=True, num_workers=nw,
                                           transform=build_train_face_transform())
            else:
                loader = build_audio_loader(str(REPO / csv), batch_size=bs,
                                            shuffle=True, num_workers=nw)
            it = iter(loader)
            next(it)                      # warmup
            t0 = time.perf_counter()
            n = 0
            for _ in range(5):
                next(it)
                n += 1
            dt = time.perf_counter() - t0
            rate = n * bs / dt
            rows.append({"num_workers": nw, "samples_per_s": rate})
            print(f"  num_workers={nw}  {rate:>8.1f} mẫu/s")
            del it, loader
        except Exception as exc:  # noqa: BLE001
            print(f"  num_workers={nw}  ❌ {exc}")
    return rows


def bench_compile(branch: str, bs: int):
    """Đo thời gian compile và lợi ích của torch.compile."""
    print("\n" + "=" * 66)
    print("TORCH.COMPILE — thời gian compile & lợi ích")
    print("=" * 66)

    model = build_model(branch).cuda()
    x = dummy_input(branch, bs).cuda()
    y = torch.randint(0, 10, (bs,)).cuda()
    lossf = torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def run(model_obj, n=6):
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = lossf(model_obj(x), y)
            loss.backward()
            opt.step()
        _sync()
        t0 = time.perf_counter()
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            loss = lossf(model_obj(x), y)
            loss.backward()
            opt.step()
        _sync()
        return (time.perf_counter() - t0) / n

    eager = run(model)
    print(f"  eager          : {eager*1000:>7.1f} ms/step")

    t0 = time.perf_counter()
    try:
        compiled = torch.compile(model, mode="max-autotune-no-cudagraphs",
                                 dynamic=False)
        run(compiled, n=2)              # trigger compile
        compile_time = time.perf_counter() - t0
        comp = run(compiled)
        print(f"  compiled       : {comp*1000:>7.1f} ms/step "
              f"(compile mất {compile_time:.0f} s)")
        gain = (eager - comp) / eager * 100
        print(f"  → cải thiện    : {gain:+.1f}%")
        print(f"  → hoàn vốn sau : "
              f"{(compile_time / max(eager - comp, 1e-9)):.0f} epoch")
    except Exception as exc:  # noqa: BLE001
        print(f"  ❌ compile lỗi: {exc}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def recommend(branch: str, rows_amp: list[dict], rows_fp32: list[dict],
              rows_cl: list[dict], dl_rows: list[dict]) -> None:
    print("\n" + "=" * 66)
    print("KHUYẾN NGHỊ CHO COLAB T4")
    print("=" * 66)

    if rows_amp:
        best = max(rows_amp, key=lambda r: r["img_per_s"])
        print(f"  Batch size     : {best['bs']}  "
              f"({best['img_per_s']:.0f} mẫu/s, VRAM {best['peak_vram_gb']:.1f} GB)")
    if dl_rows:
        best_dl = max(dl_rows, key=lambda r: r["samples_per_s"])
        print(f"  num_workers    : {best_dl['num_workers']}")
    if rows_fp32 and rows_amp:
        b32 = max(rows_fp32, key=lambda r: r["img_per_s"])
        b16 = max(rows_amp, key=lambda r: r["img_per_s"])
        print(f"  AMP FP16       : {(b16['img_per_s']/b32['img_per_s']):.2f}× "
              f"so với FP32")
    if rows_cl and rows_amp:
        b_cl = max(rows_cl, key=lambda r: r["img_per_s"])
        b_nocl = max(rows_amp, key=lambda r: r["img_per_s"])
        print(f"  channels_last  : {(b_cl['img_per_s']/b_nocl['img_per_s']):.2f}× "
              f"so với NCHW")

    print("\n  Lệnh train nên dùng:")
    print(f"    python -m src.training.baseline --branch {branch} ... "
          "--optimize-perf")
    print(f"    python -m src.training.tuner    --branch {branch} ... "
          "--optimize-perf")


def main():
    p = argparse.ArgumentParser(description="Benchmark & tối ưu Colab T4")
    p.add_argument("--branch", choices=["face", "audio"], default="face")
    p.add_argument("--skip-compile", action="store_true")
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("❌ Cần GPU. Bật: Runtime → Change runtime type → T4 GPU")
        return

    from src.training.colab_perf import setup_colab_perf

    setup_colab_perf(enable_compile=False)

    info_gpu()

    batches = ([32, 64, 128, 192, 256] if args.branch == "face"
               else [64, 128, 256, 512])

    print("\n" + "=" * 66)
    print("AMP FP16 + NCHW (mặc định)")
    print("=" * 66)
    rows_amp = bench_batch(args.branch, batches, amp=True, channels_last=False)

    print("\n" + "=" * 66)
    print("AMP FP16 + channels_last (tensor core NHWC)")
    print("=" * 66)
    rows_cl = bench_batch(args.branch, batches, amp=True, channels_last=True)

    print("\n" + "=" * 66)
    print("FP32 (không AMP) — để đo lợi ích của mixed precision")
    print("=" * 66)
    rows_fp32 = bench_batch(args.branch, batches[:3], amp=False,
                            channels_last=False)

    dl_rows = bench_dataloader(args.branch, batches[0])

    if not args.skip_compile:
        bench_compile(args.branch, batches[0])

    recommend(args.branch, rows_amp, rows_fp32, rows_cl, dl_rows)


if __name__ == "__main__":
    main()
