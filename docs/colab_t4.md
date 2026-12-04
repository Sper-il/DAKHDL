# Tối ưu công suất huấn luyện trên Google Colab T4

> Tài liệu này giải thích **tại sao** mỗi tối ưu trong `src/training/colab_perf.py`
> tồn tại, và cách bật chúng trong notebook.

## 1. Đặc tính phần cứng T4 (Google Colab)

| Thuộc tính | Giá trị | Hệ quả tối ưu |
|------------|---------|----------------|
| Kiến trúc | Turing (`sm_75`) | Có tensor core FP16, hỗ trợ **TF32** |
| VRAM | 16 GB | Batch size giới hạn bởi ảnh 224×224 |
| CPU | **2 vCPU** | `num_workers > 2` gây nghẽn cổ chai |
| RAM | ~12 GB | Phải lưu cache mel ở dạng `.npy` không phải float64 |
| Kernel CUDA | 12.x (driver phụ thuộc phiên) | `torch.compile` có thể lỗi → cần fallback |

T4 **không** phải GPU mạnh. Nó bị giới hạn bởi **bandwidth bộ nhớ** và
**số nhân CUDA core**. Vì vậy các tối ưu hiệu quả nhất không phải là "làm
model to hơn" mà là "giảm số lần phải đọc/ghi bộ nhớ".

## 2. Các tối ưu đã cài đặt

### 2.1. TF32 matmul (`torch.set_float32_matmul_precision("high")`)

T4 hỗ trợ tensor core TF32: mantissa 10 bit thay vì 23 bit của FP32. Việc
này **không đổi shape hay thuật toán**, chỉ giảm độ chính xác xuống mức
mà nghiên cứu vision/ASR vẫn chấp nhận được.

- Cơ sở: `torch.backends.cuda.matmul.allow_tf32 = True`
- Tác động: +15-25% ở các lớp FC/attention
- Rủi ro: không đáng kể với `label_smoothing` đang dùng

### 2.2. `cudnn.benchmark = True`

cuDNN có nhiều thuật toán convolution (implicit GEMM, FFT, Winograd...) với
cùng kết quả nhưng khác tốc độ. `benchmark=True` cho phép chọn thuật toán
nhanh nhất sau vài lần đo đầu tiên.

- Đánh đổi: vài giây cho lần đầu mỗi shape mới
- Tác động: +5-15%

### 2.3. AMP FP16 (`torch.amp.autocast` + `GradScaler`)

Tensor core FP16 của T4 chạy nhanh gấp đôi FP32. API mới của PyTorch 2.x:

```python
scaler = torch.amp.GradScaler("cuda")
with torch.amp.autocast("cuda", dtype=torch.float16):
    logits = model(x)
    loss = criterion(logits, y)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

⚠️ `GradScaler` chỉ khởi tạo khi `device == "cuda"` — trên CPU nó gây lỗi.
Code trong `src/training/trainer.py` đã tự kiểm tra.

### 2.4. `channels_last` (layout NHWC)

**Đây là tối ưu quan trọng nhất và thường bị bỏ sót.** Tensor core FP16
của NVIDIA chỉ hoạt động khi tensor có layout `NHWC` (channels-last).
Với layout mặc định `NCHW`, mỗi lần chạy convolution phải chuyển đổi
layout — mất đúng lợi ích của tensor core.

```python
model = model.to(memory_format=torch.channels_last)
x = x.contiguous(memory_format=torch.channels_last)
```

Cả model **và** input đều phải chuyển, nếu không sẽ mất tác dụng.

- Tác động: +10-30% ở CNN (ResNet-50, EfficientNet)
- Hiệu lực rõ nhất khi kết hợp với AMP FP16

### 2.5. `torch.compile`

Gộp nhiều kernel nhỏ thành một, sinh CUDA graph để giảm launch overhead.

**Quyết định quan trọng trong dự án này:**

| Nơi dùng | Có compile? | Lý do |
|-----------|-------------|-------|
| Tuning (30 trial) | ❌ Không | Compile mất 1-2 phút/lần → 30 trial lãng phí ~60 phút mà không hề có ích lợi |
| Final train (1 lần) | ✅ Có | Chạy 40 epoch → compile 1 lần rồi hưởng lợi 40 epoch |

Với mô hình `torch.compile`, `state_dict()` có tiền tố `_orig_mod.` nên
checkpoint không load được trực tiếp. Vì vậy compile **chỉ** bật ở final
train, và `src/training/colab_perf.py` luôn có fallback an toàn:

```python
def compile_model(model, branch="face"):
    try:
        return torch.compile(model, mode="max-autotune-no-cudagraphs",
                             dynamic=False)
    except Exception:
        return model   # fallback: vẫn train được
```

### 2.6. DataLoader: `persistent_workers` + `prefetch_factor`

Với 600 epoch (30 trial × 20 epoch), mỗi lần spawn lại worker process tốn
~2-5 giây → tổng cộng ~1 giờ lãng phí.

- `persistent_workers=True`: giữ worker sống qua các epoch
- `prefetch_factor=4`: chuẩn bị sẵn 4 batch cho mỗi worker
- `pin_memory=True` + `non_blocking=True`: chuyển CPU→GPU không phải chờ

### 2.7. `num_workers` phải bằng số vCPU

Colab chỉ có **2 vCPU**. Đặt `num_workers=4` (giá trị mặc định trong nhiều
tutorial) sẽ khiến 4 tiến trình tranh chấp 2 CPU, cộng thêm tiến trình chính
đang lo GPU → **chậm hơn** so với `num_workers=2`.

```python
def optimal_num_workers(cpu_count=None):
    if cpu_count is None:
        cpu_count = os.cpu_count() or 2
    if cpu_count <= 2:
        return max(1, cpu_count - 1)   # Colab -> 1
    return max(2, min(8, cpu_count - 1))
```

### 2.8. Cache mel-spectrogram `.npy` (nhánh tiếng)

Đây không phải tối ưu GPU mà là tối ưu **data pipeline** — và là nút thắt
lớn nhất của nhánh tiếng:

| Cách | Thời gian/mẫu | 70k mẫu/epoch |
|------|---------------|---------------|
| Đọc WAV + `librosa` tính lại mỗi epoch | ~576 ms | **12 giờ** |
| Đọc `.npy` đã cache | ~1,1 ms | **1,3 phút** |

Ngoài ra `librosa.feature.melspectrogram` với `n_fft=2048` (mặc định) mất
~1715 ms/mẫu trên CPU do fallback scipy.

> ⚠️ **Đính chính 2026-12-04 (xem `docs/decisions.md` D-19 & D-21):** một số tài liệu
> cũ khuyến nghị đổi sang `n_fft=1024` (nhanh hơn ~143 lần, tương quan > 0,988 với
> `n_fft=2048`) để tăng tốc. **Điều này KHÔNG được áp dụng** vì checkpoint đã train
> bằng `n_fft=2048` → mel lệch → accuracy suy giảm **âm thầm**.
> `src/data/build_mel_cache.py` đã được sửa về `n_fft=2048`, `hop_length=512`,
> `power_to_db(ref=max, top_db=80)`.
>
> **Cách tăng tốt đúng cách:** cache mel `.npy` **một lần** rồi đọc lại mỗi epoch
> (1,1 ms/mẫu, nhanh hơn 12 giờ/epoch) — giữ nguyên chuẩn mel.

Dùng `soundfile` thay `librosa.load` cũng nhanh hơn ~90 lần (4 ms vs 373 ms).

## 3. Cách bật

### 3.1. Trong notebook

Notebook `tune_face_colab.ipynb` / `tune_audio_colab.ipynb` có sẵn ô
**"TỐI ƯU CÔNG SUẤT cho T4"** ở ô 4. Ô này:

- bật TF32 + cudnn.benchmark
- chọn `BATCH_SIZE` theo VRAM thực tế (đo bằng vài forward/backward thật)
- chọn `NUM_WORKERS` theo số vCPU
- in báo cáo hiệu năng

Tất cả lệnh train phía sau tự động có `--optimize-perf`.

### 3.2. Từ dòng lệnh

```bash
python -m src.training.baseline --branch face --optimize-perf ...
python -m src.training.tuner    --branch face --optimize-perf ...
python -m src.training.variant_search --branch face --optimize-perf ...
```

### 3.3. Đo trước khi train (khuyến nghị)

```bash
python scripts/colab_perf_check.py --branch face
```

Script này benchmark:
- forward+backward theo batch size tăng dần (dừng trước OOM)
- NCHW vs channels_last
- FP32 vs AMP FP16
- thời gian compile và lợi ích của `torch.compile`
- overhead DataLoader theo `num_workers`

và in ra khuyến nghị cuối cùng.

## 4. Batch size khởi đầu cho T4

| Nhánh | Variant | Batch size | Ghi chú |
|-------|---------|-----------|--------|
| Mặt | `resnet50_gray` (224×224) | 64 | An toàn; thử 128 nếu VRAM còn |
| Mặt | `efficientnet_b0_gray` | 128 | Nhẹ hơn nhiều |
| Mặt | `vit_small_gray` | 32 | ViT nhạy cảm với batch size |
| Tiếng | `cnn_mel_4blocks` (128×128) | 256 | Mel rất nhẹ |
| Tiếng | `bilstm_mel` | 128 | LSTM tuần tự, không scale tốt |
| Tiếng | `wav2vec2_base` | 16 | Model lớn, waveform thô |

`--optimize-perf` tự đo và chọn — không cần hardcode.

## 5. Nguyên tắc bất di bất dịch

1. **Không tune trên test.** Mọi lựa chọn siêu tham số và trọng số fusion
   đều dựa trên `val`.
2. **Mọi tối ưu phải có fallback.** `torch.compile` có thể lỗi trên một số
   phiên bản PyTorch/CUDA — pipeline không được vì thế mà hỏng.
3. **Số liệu phải truy được về file.** Mọi khuyến nghị đều kèm log và
   nằm trong `metrics.json`.
4. **Không đánh đổi độ chính xác với tốc độ** một cách im lặng. TF32 và
   các tham số tối ưu khác đều được ghi rõ trong tài liệu và trong code.
   **Riêng `n_fft` phải giữ `2048`** (chuẩn checkpoint) — tốc độ được tăng
   bằng **cache mel**, không bằng cách đổi tham số mel.

## 6. Liên kết

| File | Vai trò |
|------|---------|
| `src/training/colab_perf.py` | Module tối ưu (TF32, channels_last, compile, batch size, num_workers) |
| `scripts/colab_perf_check.py` | Script benchmark & khuyến nghị |
| `src/data/build_mel_cache.py` | Cache mel `.npy` cho nhánh tiếng |
| `src/data/audio_dataset.py` | `soundfile` + **mel canonical `n_fft=2048`** (`src/data/mel.py`) + đọc cache |
| `src/training/trainer.py` | `channels_last`, AMP, early stopping |
| `src/data/dataloaders.py` | `persistent_workers`, `prefetch_factor` |
| `notebooks/tune_*_colab.ipynb` | Ô tối ưu + `--optimize-perf` |
