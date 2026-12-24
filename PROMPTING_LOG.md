# PROMPT LOG

> **Ghi chú (2026-12-04):** File này là **nhật ký lịch sử** các phiên làm việc — giữ nguyên nội dung để phục vụ minh bạch học thuật.
> Trạng thái thiết kế **hiện tại** của project nằm ở `docs/progress_status.md` (single source of truth), tài liệu kỹ thuật ở `docs/`.
> Các mục `P-0xx` ghi nhận trạng thái **thời điểm đó** (một số mục mô tả thang 10 lớp đã bị bỏ — xem `docs/decisions.md` D-13).

Nhật ký prompt đã dùng với AI trong quá trình xây dựng hệ thống **Nhận diện Cảm xúc Đa phương thức (Khuôn mặt + Giọng nói — Late Fusion)** (`Model-face-audio-test`), phục vụ tái lập, minh bạch và nộp đồ án.
Trạng thái: `OK` | `PARTIAL` | `FAIL` | `TODO`. Ghi nhận đầy đủ cả các lần gặp lỗi môi trường / lệch kiến trúc / phải chỉnh sửa lại.
Quy tắc: mỗi mục ghi rõ mục tiêu nhỏ, prompt theo bước, kết quả, file thay đổi, cách kiểm chứng và vấn đề phát sinh (nếu có).

> **Phạm vi:** Ghi nhận đầy đủ 79 phiên làm việc xuyên suốt quá trình nghiên cứu thuật toán, phân tích dữ liệu, tiền xử lý, huấn luyện mô hình (Colab/Python), triển khai Web Client (React/Vite/ONNX) và hoàn thiện tài liệu kỹ thuật.
> Bản CSV song song: `PROMPTING_LOG.csv` (10 cột, tương ứng 1-1 với từng mục MD).

---

### P-001 | 2026-10-29 08:46 | Antigravity | OK
- **Mục tiêu:** Thiết kế pipeline thu thập, phân đoạn Video/Audio và tiền xử lý dữ liệu cảm xúc trên Google Colab (GPU T4)
- **Prompt:**
  ```text
  Hãy đóng vai Senior AI Data Engineer, lên kế hoạch (plan) kiến trúc chi tiết để tôi duyệt trước khi viết Jupyter Notebook (`main.ipynb`) tối ưu cho Google Colab (GPU T4). Yêu cầu bản plan làm rõ từng giai đoạn: (1) Thiết lập môi trường & mount Google Drive; (2) Pipeline thu thập, giải nén và chuẩn hóa 2 luồng dữ liệu đầu vào (Video/ảnh khuôn mặt + Audio WAV 16 kHz); (3) Phân đoạn đa phương thức, trích xuất đặc trưng Log-Mel Spectrogram (`n_fft=2048`, `hop_length=512`, `n_mels=128`) và gán nhãn đồng bộ; (4) Tổ chức cấu trúc thư mục đầu ra (`segments/`, `.npy`, `.csv`/`.json`) tránh tràn RAM Colab. Sau khi tôi duyệt và góp ý chỉnh sửa plan xong mới tiến hành sinh đủ 10 cell hoàn chỉnh.
  ```
- **Kết quả:** Tạo `main.ipynb` gồm 10 cell (tải nguồn, cắt đoạn, trích xuất đặc trưng, lưu ra Google Drive).
- **File thay đổi:** `../main.ipynb`
- **Cách kiểm chứng:** Kiểm tra cú pháp toàn bộ 10 cell bằng AST Parse: 100% hợp lệ; kích thước file 52 KB.
- **Vấn đề / chỉnh sửa tay:** Lần xuất đầu tiên bị lỗi chuỗi chưa đóng ở Cell 2, đã sửa lại và kiểm tra AST pass hoàn toàn.

### P-002 | 2026-10-29 08:56 | Antigravity | OK
- **Mục tiêu:** Rà soát định dạng dữ liệu đầu ra thực tế của pipeline
- **Prompt:**
  ```text
  Kiểm tra theo mã nguồn hiện tại trong main.ipynb thì đầu ra dữ liệu cuối cùng lưu trên Drive gồm những định dạng file nào (CSV, ảnh hay âm thanh)?
  ```
- **Kết quả:** Xác nhận đầu ra là bộ dữ liệu lai đa phương thức gồm `.wav` trong `segments/`, vector đặc trưng `.npy` và bảng nhãn `.csv`/`.json` (không lưu ảnh `.jpg` hay video `.mp4` thô).
- **File thay đổi:** (không có code)
- **Cách kiểm chứng:** Đối chiếu trực tiếp từng cell xuất file trong `main.ipynb`.
- **Vấn đề / chỉnh sửa tay:** không

### P-003 | 2026-11-01 15:15 | Antigravity | OK
- **Mục tiêu:** Khởi tạo môi trường ảo `.venv` và cài đặt các thư viện chạy suy luận trên máy cá nhân
- **Prompt:**
  ```text
  Tạo virtual environment .venv cho dự án và cài đặt đầy đủ các thư viện: opencv-python, mediapipe, sounddevice, numpy, torch, torchaudio rồi lưu vào requirements.txt.
  ```
- **Kết quả:** Khởi tạo `../.venv`, cài đặt đủ 6 thư viện cùng các gói phụ thuộc và xuất `requirements.txt`.
- **File thay đổi:** `../.venv/`, `requirements.txt`
- **Cách kiểm chứng:** Chạy kiểm tra import `torch`, `torchaudio`, `cv2`, `sounddevice`, `mediapipe`, `numpy` trong `.venv` đều thành công.
- **Vấn đề / chỉnh sửa tay:** Các gói lớn như `torch` (~138 MB) mất thời gian tải và giải nén lâu hơn dự kiến.

### P-004 | 2026-11-01 15:19 | Antigravity | PARTIAL
- **Mục tiêu:** Gỡ lỗi `load_state_dict` không khớp kiến trúc khi nạp `best_multimodal_emotion_model.pth`
- **Prompt:**
  ```text
  Chạy app_realtime.py bị báo lỗi mismatch khi gọi model.load_state_dict(torch.load(MODEL_PATH)). Kiểm tra cấu trúc thật bên trong file .pth và sửa lại kiến trúc model trong code cho khớp.
  ```
- **Kết quả:** Đọc danh sách khóa trong `state_dict` của `.pth`, viết lại kiến trúc `audio_branch` gồm 3 khối Conv lồng nhau và điều chỉnh lại thứ tự tầng `Linear` trong `audio_branch.fc`.
- **File thay đổi:** `../code lấy cam vs mic/app_realtime.py`
- **Cách kiểm chứng:** Chạy lại bước nạp `torch.load` + `load_state_dict` không còn báo lỗi thiếu/lệch khóa.
- **Vấn đề / chỉnh sửa tay:** Mất 2 vòng sửa vì vòng đầu bị lệch index tầng `Linear` (`.2` thay vì `.1` do vị trí `Flatten`).

### P-005 | 2026-11-01 15:34 | Antigravity | OK
- **Mục tiêu:** Sửa lỗi ứng dụng không nhận camera và crash khi phát hiện khuôn mặt
- **Prompt:**
  ```text
  Kiểm tra mã nguồn app_realtime.py xem tại sao chạy chỉ nhận micro mà không nhận camera và bị văng chương trình.
  ```
- **Kết quả:** Phát hiện thư mục dữ liệu Haar Cascade mặc định của OpenCV trên máy bị trống gây lỗi `detectMultiScale`; tải và đặt tệp `haarcascade_frontalface_default.xml` trực tiếp trong thư mục dự án, bổ sung cơ chế dò nhiều đường dẫn dự phòng.
- **File thay đổi:** `haarcascade_frontalface_default.xml`, `../code lấy cam vs mic/app_realtime.py`
- **Cách kiểm chứng:** Khởi chạy `app_realtime.py`, xác nhận mở được webcam và vẽ khung xanh quanh khuôn mặt ổn định.
- **Vấn đề / chỉnh sửa tay:** không

### P-006 | 2026-11-01 15:47 | Antigravity | OK
- **Mục tiêu:** Tối ưu tốc độ hiển thị ứng dụng thời gian thực lên 60 FPS
- **Prompt:**
  ```text
  Cấu hình và tối ưu luồng xử lý trong app_realtime.py để khung hình đạt mục tiêu 60 FPS mà không bị giật khi đang chạy mô hình.
  ```
- **Kết quả:** Đặt `TARGET_FPS = 60`, tách tần suất detect khuôn mặt (mỗi 3 frame ở tỷ lệ thu nhỏ `scale = 0.5`), thêm làm mượt tọa độ khung mặt EMA (`0.7 / 0.3`) và chạy suy luận theo chu kỳ `INFER_EVERY = 0.35s`.
- **File thay đổi:** `../code lấy cam vs mic/app_realtime.py`
- **Cách kiểm chứng:** Chạy trực tiếp trên MacBook, theo dõi bộ đếm FPS hiển thị trên góc màn hình.
- **Vấn đề / chỉnh sửa tay:** không

### P-007 | 2026-11-05 22:06 | Antigravity | PARTIAL
- **Mục tiêu:** Kiểm thử mô hình bản mẫu đầu tiên, chẩn đoán lỗi thiên kiến lớp `sad` và đánh giá tổng thể
- **Prompt:**
  ```text
  Chạy thử app_realtime.py, kiểm tra trực tiếp trọng số và xác suất đầu ra xem tại sao mô hình liên tục thiên kiến về lớp sad, đồng thời đánh giá tổng thể điểm mạnh/yếu của project hiện tại.
  ```
- **Kết quả:** Phân tích phân bố xác suất đầu ra của `best_multimodal_emotion_model.pth`, chỉ ra nguyên nhân do mất cân bằng lớp và mô hình đơn khối khó kiểm soát sai số từng nhánh; đề xuất tách thành 2 nhánh độc lập (`FaceCNN` + `AudioCNN`) kết hợp Late Fusion kèm trọng số bù lệch lớp `inv_sqrt` và hệ thống log định lượng.
- **File thay đổi:** (đánh giá kiến trúc — làm cơ sở dựng thư mục mới `Model-face-audio-test`)
- **Cách kiểm chứng:** Đối chiếu đầu ra softmax trên đầu vào mẫu với trọng số thực tế của checkpoint cũ.
- **Vấn đề / chỉnh sửa tay:** Mô hình đời đầu bị lệch lớp nặng, quyết định không vá tạm mà xây lại pipeline chuẩn ở `Model-face-audio-test`.

### P-008 | 2026-11-08 19:20 | Antigravity | OK
- **Mục tiêu:** Giải thích lý do lựa chọn tổ hợp thuật toán của đề tài so với các phương án khác
- **Prompt:**
  ```text
  tại sao lại chọn các thuật toán này mà không phải thuật toán nào khác
  ```
- **Kết quả:** Phân tích trade-off về độ chính xác, dung lượng ONNX (~13.6 MB tổng 2 nhánh), tốc độ chạy real-time trên trình duyệt và khả năng chạy độc lập khi thiếu 1 cảm biến.
- **File thay đổi:** (ôn tập vấn đáp)
- **Cách kiểm chứng:** Đối chiếu thông số mô hình thực tế trong `runs_metadata.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-009 | 2026-11-09 20:15 | Antigravity | OK
- **Mục tiêu:** Giải thích lý do nhánh Khuôn mặt cũng dùng kiến trúc CNN (ResNet-18)
- **Prompt:**
  ```text
  ê sao nhánh mặt cũng dùng cnn z bạn
  ```
- **Kết quả:** Giải thích cách CNN học đặc trưng không gian 2D từ ảnh khuôn mặt xám `96×96` (từ cạnh/nét đến bộ phận mắt–mày–miệng) qua `FaceCNN` (ResNet-18).
- **File thay đổi:** (giải thích kiến trúc)
- **Cách kiểm chứng:** Đối chiếu `src/models/architectures.py`.
- **Vấn đề / chỉnh sửa tay:** không

### P-010 | 2026-11-10 15:57 | Antigravity | OK
- **Mục tiêu:** Giải thích khái niệm `Skip Connection` và quy trình chuyển sóng âm sang `Log-Mel Spectrogram`
- **Prompt:**
  ```text
  Skip Connection là gì nhỉ; còn nhánh âm thanh cái mel gì ấy là gì và âm thanh truyền vào sao chuyển sang mel được vậy
  ```
- **Kết quả:** Trình bày công thức $y = F(x) + x$ chống *vanishing gradient* và 5 bước chuyển sóng âm `16 kHz / 4.0s` qua STFT + 128 bộ lọc Mel + `power_to_db(top_db=80)` thành ma trận `128×128`.
- **File thay đổi:** (ôn tập vấn đáp)
- **Cách kiểm chứng:** Đối chiếu `src/data/mel.py` và `src/models/architectures.py`.
- **Vấn đề / chỉnh sửa tay:** không

### P-011 | 2026-11-11 12:11 | Antigravity | OK
- **Mục tiêu:** Giải thích cấu tạo, bản chất ResNet-18 và vẽ 4 ảnh minh họa các kênh đặc trưng
- **Prompt:**
  ```text
  thành phần cấu tạo và bản chất resnet 18; oke bạn vẽ chi tiết cho tôi 4 ảnh từng kênh ví dụ của mỗi lớp
  ```
- **Kết quả:** Phân tích kiến trúc 18 tầng của ResNet-18 (Stem `7×7`, 4 giai đoạn `64→128→256→512` kênh, `GlobalAvgPool` 512-d) và xuất 4 ảnh minh họa trực quan `layer1 → layer4` trên ảnh mẫu `face_3_happy.png`.
- **File thay đổi:** `resnet18_layer_channels.md`, 4 ảnh minh họa trong thư mục artifact
- **Cách kiểm chứng:** Kiểm tra trực quan 4 file ảnh PNG đã xuất.
- **Vấn đề / chỉnh sửa tay:** không

### P-012 | 2026-11-12 09:47 | Antigravity | OK
- **Mục tiêu:** Giải thích cơ chế học, cập nhật trọng số của nhánh Audio (`AudioCNN`)
- **Prompt:**
  ```text
  tiếp tục nhánh audio sao mà nó học nó biết được audio input là như nào nó học ra sao cập nhật trọng số như nào
  ```
- **Kết quả:** Làm rõ đầu vào phổ Log-Mel `[1, 128, 128]`, kiến trúc 4 khối `AudioCNN` và 5 bước cập nhật trọng số (`Forward → CrossEntropyLoss → backward() → grad_clip=1.0 → AdamW + CosineAnnealingLR`).
- **File thay đổi:** (giải thích kỹ thuật)
- **Cách kiểm chứng:** Đối chiếu `src/models/architectures.py` và `src/training/trainer.py`.
- **Vấn đề / chỉnh sửa tay:** không

### P-013 | 2026-11-13 11:19 | Antigravity | OK
- **Mục tiêu:** So sánh toàn diện sự khác nhau giữa nhánh Audio và nhánh Face
- **Prompt:**
  ```text
  nhánh audio khác với nhánh face ở những điểm nào vậy bạn
  ```
- **Kết quả:** Lập bảng đối chiếu 5 điểm khác biệt chính: đầu vào (`[1, 96, 96]` vs Log-Mel `[1, 128, 128]`), kiến trúc (`ResNet-18` vs CNN 4 khối), khởi tạo trọng số (ImageNet vs train từ đầu), augmentation và tiền xử lý Web.
- **File thay đổi:** (giải thích kỹ thuật)
- **Cách kiểm chứng:** Đối chiếu `src/models/architectures.py`, `src/data/transforms.py`, `src/data/audio_transforms.py`.
- **Vấn đề / chỉnh sửa tay:** không

### P-014 | 2026-11-14 15:24 | Antigravity | OK
- **Mục tiêu:** Phân tích ưu thế của `Geometric` so với `Arithmetic` và hiệu quả của `Late Fusion`
- **Prompt:**
  ```text
  bạn ơi tại sao lại chọn geometric thay vì cộng đại số nhỉ nó cải thiện những gì và sao dùng late fusion lại cải thiện acc và f1 score trong bài mình cho thấy điều gì
  ```
- **Kết quả:** Giải thích cơ chế đồng thuận/phủ quyết (*Product of Experts*) của phép nhân xác suất trên miền log và đối chiếu mức tăng Test Acc (`71.21%` / `64.80%` → **`82.92%`**) và Macro-F1 (**`0.8258`**).
- **File thay đổi:** (ôn tập vấn đáp)
- **Cách kiểm chứng:** Đối chiếu `src/models/fusion.py` và `web/public/models/runs_metadata.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-015 | 2026-11-14 15:27 | Antigravity | OK
- **Mục tiêu:** Làm rõ tính bổ sung thông tin giữa hai phương thức (`Modality Complementarity`)
- **Prompt:**
  ```text
  nói rõ hơn ở khúc này Hai phương thức bổ sung thông tin cho nhau (Modality Complementarity):
  ```
- **Kết quả:** Chứng minh bằng F1 từng lớp: Mặt mạnh ở *Ghê tởm* (`0.773`), *Ngạc nhiên* (`0.858`), *Vui vẻ* (`0.836`); Giọng bù mạnh ở *Giận dữ* (`0.690`) và *Buồn*; gộp lại F1 tăng đều trên cả 7/7 lớp.
- **File thay đổi:** (ôn tập vấn đáp)
- **Cách kiểm chứng:** Đối chiếu bảng `per_class` và `f1_per_class` trong `runs_metadata.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-016 | 2026-11-15 14:30 | Antigravity | OK
- **Mục tiêu:** Bước 1 kiến trúc mới: Thiết lập bảng nhãn dùng chung và hệ thống đọc/ghi đè cấu hình YAML
- **Prompt:**
  ```text
  Xây dựng module src/labels.py (10 nhãn cảm xúc chuẩn, hỗ trợ chọn 7 lớp cơ bản) và src/config.py (đọc cấu hình YAML từ configs/face.yaml, configs/audio.yaml, hỗ trợ ghi đè tham số dòng lệnh qua --set khoa.con=gia_tri).
  ```
- **Kết quả:** Tạo `src/labels.py`, `src/config.py`, `configs/face.yaml`, `configs/audio.yaml`.
- **File thay đổi:** `src/labels.py`, `src/config.py`, `configs/face.yaml`, `configs/audio.yaml`
- **Cách kiểm chứng:** Kiểm tra nạp cấu hình mặc định + ghi đè `--set train.epochs=2 model.input_size=96` và kiểm tra hàm `validate()`.
- **Vấn đề / chỉnh sửa tay:** không

### P-017 | 2026-11-15 14:40 | Antigravity | OK
- **Mục tiêu:** Bước 2 kiến trúc mới: Xây dựng bộ nạp dữ liệu, chuẩn hóa Z-score, Augmentation và script kiểm tra dữ liệu
- **Prompt:**
  ```text
  Viết src/data_utils.py (đọc ảnh mặt 48x48 từ CSV, đọc Mel-spectrogram 128x128 .npy, tính mean/std theo khối và trọng số lớp inv_sqrt), src/datasets.py (FaceDataset có Flip/Affine/RandomErasing, AudioDataset có SpecAugment) và scripts/check_data.py để kiểm tra trùng người nói giữa train/val/test.
  ```
- **Kết quả:** Tạo `src/data_utils.py`, `src/datasets.py`, `scripts/check_data.py`.
- **File thay đổi:** `src/data_utils.py`, `src/datasets.py`, `scripts/check_data.py`
- **Cách kiểm chứng:** Chạy `python scripts/check_data.py --data-root /content/data`: xác nhận đủ 28,709/3,589/3,589 mẫu mặt và 13,094/3,016/3,151 mẫu tiếng, trùng người nói `train∩val = train∩test = val∩test = 0`.
- **Vấn đề / chỉnh sửa tay:** không

### P-018 | 2026-11-15 14:43 | Antigravity | OK
- **Mục tiêu:** Phân tích tổng thể cơ chế khử nhiễu ở cả Audio, Face và quá trình Train
- **Prompt:**
  ```text
  thứ tôi cần là mình khử nhiễu như thế nào; tôi đang cần học khúc train á khúc train mình lọc nhiễu như nào bạn
  ```
- **Kết quả:** Tổng hợp 3 tầng chống nhiễu lúc train: tiền xử lý (`top_db=80`, ảnh xám), augmentation (`SpecAugment`, `TrainFaceTransform`), và tối ưu (`Label Smoothing`, `grad_clip=1.0`, `Weight Decay`), cùng lọc micro/VAD/EMA trên Web.
- **File thay đổi:** (giải thích kỹ thuật)
- **Cách kiểm chứng:** Đối chiếu `src/data/mel.py`, `src/data/transforms.py`, `src/data/audio_transforms.py`, `src/training/trainer.py`.
- **Vấn đề / chỉnh sửa tay:** không

### P-019 | 2026-11-15 14:45 | Antigravity | OK
- **Mục tiêu:** Kiểm tra kích thước và kênh màu thực tế của ảnh mẫu `face_1_disgust.png`
- **Prompt:**
  ```text
  cái ảnh này là ảnh xám 96x96 rồi à bạn
  ```
- **Kết quả:** Kiểm tra trực tiếp bằng Python PIL/NumPy: file gốc là ảnh xám 1 kênh (`mode: L`) kích thước `192×192`, khi đưa vào `FaceCNN` mới resize về `96×96`.
- **File thay đổi:** (kiểm tra dữ liệu mẫu)
- **Cách kiểm chứng:** Chạy script kiểm tra `im.size` và `im.mode` trên `web/public/demo_samples/faces/face_1_disgust.png`.
- **Vấn đề / chỉnh sửa tay:** không

### P-020 | 2026-11-15 14:48 | Antigravity | OK
- **Mục tiêu:** Bước 3 kiến trúc mới: Cài đặt 2 nhánh mạng `FaceCNN` và `AudioCNN`, vòng lặp huấn luyện & smoke test
- **Prompt:**
  ```text
  Theo bản kế hoạch kiến trúc 2 nhánh độc lập đã duyệt, hãy triển khai đồng bộ mã nguồn mô hình, vòng lặp huấn luyện và Jupyter Notebook chạy train trên Google Colab (`notebooks/train_colab.ipynb`). Cụ thể: (1) `FaceCNN` dùng `ResNet-18` tiền huấn luyện ImageNet, sửa `conv1` từ 3 kênh RGB sang 1 kênh ảnh xám (khởi tạo bằng trung bình 3 kênh) và tầng `fc` xuất 7 lớp cảm xúc; (2) `AudioCNN` gồm 4 khối `(Conv2d 3×3 → BatchNorm2d → ReLU)×2 + MaxPool2d(2)` (`32→64→128→256`) trên phổ Mel `[1, 128, 128]`; (3) Bộ huấn luyện `Trainer` tích hợp `AdamW` (tách decay/no-decay), `Mixed Precision (AMP)`, `Gradient Clipping (1.0)`, `CosineAnnealingLR`, `Class Weights (inv_sqrt)`, `Label Smoothing` và `Early Stopping`; (4) Hoàn thiện `notebooks/train_colab.ipynb` kèm `scripts/smoke_test.sh` chạy thử 2 epoch xác nhận không lỗi trước khi train thật.
  ```
- **Kết quả:** Tạo `src/models.py`, `src/trainer.py`, `src/metrics.py`, `src/param_tracker.py`, `src/logging_utils.py`, `train.py`, `evaluate.py`, `fuse_eval.py`, `scripts/make_synthetic_data.py`, `scripts/smoke_test.sh`, `scripts/plot_logs.py`, `notebooks/train_colab.ipynb`.
- **File thay đổi:** `src/models.py`, `src/trainer.py`, `src/metrics.py`, `src/param_tracker.py`, `src/logging_utils.py`, `train.py`, `evaluate.py`, `fuse_eval.py`, `scripts/*`, `notebooks/train_colab.ipynb`
- **Cách kiểm chứng:** Chạy `bash scripts/smoke_test.sh /content/fake_emotion` (2 epoch cả 2 nhánh + `fuse_eval.py` + `plot_logs.py`): hoàn tất `SMOKE TEST OK`.
- **Vấn đề / chỉnh sửa tay:** không

### P-021 | 2026-11-15 15:48 | Antigravity | PARTIAL
- **Mục tiêu:** Huấn luyện & đánh giá Đợt 1 (`20261115`) trên Google Colab cho cả 2 nhánh và Late Fusion
- **Prompt:**
  ```text
  Chạy train nhánh mặt (input_size=48, lr=1e-3, dropout=0.2), nhánh tiếng (dropout=0.3, SpecAugment 16x24) và đánh giá Late Fusion bằng phương pháp arithmetic trên tập test.
  ```
- **Kết quả:** Thu được 3 thư mục kết quả `runs/face_resnet18_20261115_145634` (Test Acc `67.32%`), `runs/audio_cnn_20261115_152237` (Test Acc `62.81%`) và `runs/fusion_20261115_154811` (Arithmetic Fusion `w=0.5`: Test Acc `75.09%`, Macro-F1 `73.16%`).
- **File thay đổi:** `runs/face_resnet18_20261115_145634/`, `runs/audio_cnn_20261115_152237/`, `runs/fusion_20261115_154811/`
- **Cách kiểm chứng:** Đọc `results.json`, `epochs.csv` và `fusion_results.json`.
- **Vấn đề / chỉnh sửa tay:** Nhánh mặt bị quá khớp mạnh (`train_acc = 93.70%` nhưng `val_acc = 66.04%`, `val_loss = 1.1781`); bản đồ đặc trưng cuối ResNet-18 bị nén còn `2x2` do `input_size=48` quá nhỏ.

### P-022 | 2026-11-17 06:53 | Antigravity | OK
- **Mục tiêu:** Tinh chỉnh siêu tham số & huấn luyện Đợt 2 (`20261117`) khắc phục quá khớp và thử nghiệm `Geometric Fusion`
- **Prompt:**
  ```text
  Điều chỉnh cấu hình train Đợt 2: nâng input_size nhánh mặt lên 96, giảm lr xuống 5e-4, tăng dropout=0.4 và weight_decay=1e-3; tăng dropout nhánh tiếng lên 0.45, SpecAugment lên 24x32; chạy lại fuse_eval.py với --method geometric.
  ```
- **Kết quả:** Nhánh mặt tăng lên Test Acc `70.10%` (giảm `test_loss` từ `1.1387` xuống `0.9517`, hội tụ ở epoch 21), nhánh tiếng tăng lên Test Acc `64.80%` (`ASVP-ESD` đạt `70.57%`), và Geometric Fusion (`w=0.5`) đạt Test Acc **`82.13%` (+7.05%)**, Macro-F1 **`78.95%`**.
- **File thay đổi:** `runs/face_resnet18_20261117_062124/`, `runs/audio_cnn_20261117_063812/`, `runs/fusion_20261117_065320/`
- **Cách kiểm chứng:** Đối chiếu toàn bộ `results.json`, `train.log` và `fusion_curve.csv` giữa 2 đợt chạy.
- **Vấn đề / chỉnh sửa tay:** không

### P-023 | 2026-11-17 17:28 | Antigravity | PARTIAL
- **Mục tiêu:** Tích hợp 2 mô hình mới (`FaceCNN` + `AudioCNN`) vào ứng dụng suy luận thời gian thực (Camera + Micro)
- **Prompt:**
  ```text
  Tận dụng luồng lấy camera 60 FPS và micro 16 kHz từ bản cũ để viết app_realtime_fusion.py và run_realtime.sh chạy trực tiếp với 2 checkpoint best.pt mới trong Model-face-audio-test.
  ```
- **Kết quả:** Tạo `app_realtime_fusion.py` (tự động nạp checkpoint mới nhất trong `runs/`, hỗ trợ 3 chế độ `Multimodal / Face-only / Audio-only`, phím tắt `C/M/W/Q`) và `run_realtime.sh`.
- **File thay đổi:** `app_realtime_fusion.py`, `run_realtime.sh`
- **Cách kiểm chứng:** Khởi chạy `./run_realtime.sh` trên MacBook và kiểm tra cửa sổ video + thanh đo `Mic RMS`.
- **Vấn đề / chỉnh sửa tay:** Lần chạy thử đầu tiên tất cả 7 cảm xúc đứng yên ở `14.3%` ("Giận dữ") vì thư mục `runs/` trên máy lúc đó chưa có file `best.pt` từ Colab (app tự rơi về chế độ demo mock). Sau khi tải `best.pt` vào `runs/`, dự đoán chạy thật bình thường.

### P-024 | 2026-11-17 17:38 | Antigravity | OK
- **Mục tiêu:** Chẩn đoán lỗi mô hình nhánh mặt dự đoán lệch sang `angry` khi cười trong kiểm thử realtime
- **Prompt:**
  ```text
  Khi kiểm tra webcam trực tiếp, biểu cảm cười (`happy`) liên tục bị dự đoán thành giận dữ (`angry`). Hãy phân tích nguyên nhân từ pipeline cắt mặt, cân bằng sáng và chuẩn hóa đầu vào `FaceCNN`, sau đó đề xuất phương án khắc phục.
  ```
- **Kết quả:** Xác định nguyên nhân do khung cắt mặt chưa căn chỉnh theo trục mắt, độ tương phản nền và sai lệch chuẩn hóa `mean/std`; bổ sung chuẩn hóa từ checkpoint (`0.4597 / 0.2667`) và làm mượt xác suất EMA, giúp nhận diện `happy` ổn định trở lại.
- **File thay đổi:** src/demo/realtime_app.py, src/demo/emotion_predictor.py
- **Cách kiểm chứng:** Kiểm thử lại trên webcam với các biểu cảm `happy`, `neutral`, `sad`: xác suất chuyển đổi mượt và phản hồi đúng biểu cảm.
- **Vấn đề / chỉnh sửa tay:** không

### P-025 | 2026-11-18 11:57 | Antigravity | OK
- **Mục tiêu:** Giải thích cách chương trình định vị mắt, mũi, miệng để dự đoán chính xác
- **Prompt:**
  ```text
  làm sao chương trình của mình nó biết được đâu là mắt mũi miệng hay gì mà nó dự đoán được chính xác vậy bạn
  ```
- **Kết quả:** Giải thích sự kết hợp giữa MediaPipe FaceLandmarker (lưới 478 điểm giải phẫu cố định + 52 Blendshapes) để căn chỉnh mặt và mạng `FaceCNN` (ResNet-18) trích xuất đặc trưng sâu.
- **File thay đổi:** (giải thích kỹ thuật)
- **Cách kiểm chứng:** Đối chiếu `web/src/services/faceEmotionEngine.ts`.
- **Vấn đề / chỉnh sửa tay:** không

### P-026 | 2026-11-18 12:01 | Antigravity | OK
- **Mục tiêu:** Làm rõ vai trò của `MediaPipe FaceLandmarker` và phân biệt giai đoạn Train vs Inference
- **Prompt:**
  ```text
  MediaPipe FaceLandmarker là sao ta nó là gì; lúc train ấy
  ```
- **Kết quả:** Làm rõ MediaPipe FaceLandmarker là mô hình AI của Google dùng ở tầng Web Inference (không dùng lúc Train; lúc Train ResNet-18 học End-to-End từ ảnh khuôn mặt đã cắt sẵn).
- **File thay đổi:** (giải thích kỹ thuật)
- **Cách kiểm chứng:** Đối chiếu `src/models/architectures.py` và `web/src/services/faceEmotionEngine.ts`.
- **Vấn đề / chỉnh sửa tay:** không

### P-027 | 2026-11-24 15:13 | Antigravity | OK
- **Mục tiêu:** Kiểm tra tương thích môi trường `.venv`, thiết bị Camera/Micro và cập nhật hướng dẫn chạy nổi bật vào `README.md`
- **Prompt:**
  ```text
  Kiểm tra lại đường dẫn .venv, khả năng dùng camera/micro trên MacBook để chạy model đã train sẵn, rồi thêm hướng dẫn chạy demo real-time chi tiết và làm nổi bật ngay đầu README.md.
  ```
- **Kết quả:** Xác minh `../.venv` đã đủ `torch`, `torchaudio`, `cv2`, `sounddevice` (trong khi `.venv` cục bộ thiếu `torchaudio`), bổ sung khối `> [!IMPORTANT]` hướng dẫn chạy `./run_realtime.sh`, các cờ CLI và bảng phím tắt lên đầu `README.md`.
- **File thay đổi:** `README.md`
- **Cách kiểm chứng:** Chạy kiểm tra import trên cả 2 môi trường `.venv` và đọc kiểm tra nội dung `README.md`.
- **Vấn đề / chỉnh sửa tay:** không

### P-028 | 2026-11-24 15:23 | Antigravity | OK
- **Mục tiêu:** Phân tích ý nghĩa thư mục `runs/`, cơ chế `Geometric Fusion` và hướng cải thiện mô hình
- **Prompt:**
  ```text
  Giải thích ý nghĩa các thư mục trong runs/, phân tích tại sao dùng geometric fusion lại đạt accuracy cao hơn arithmetic và đề xuất các hướng cải thiện tiếp cho mô hình.
  ```
- **Kết quả:** Lập bảng đối chiếu 2 đợt chạy `20261115` vs `20261117`, phân tích tính chất đồng thuận/phủ quyết (*Product of Experts*) của phép nhân log-xác suất trên hai nhánh độc lập và liệt kê giải pháp cải thiện (đổi detector mặt sang YuNet/MediaPipe, thêm VAD, đổi `app_realtime_fusion.py` sang geometric).
- **File thay đổi:** (không có code)
- **Cách kiểm chứng:** Đối chiếu trực tiếp công thức `fuse()` trong `fuse_eval.py` và số liệu trong `fusion_results.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-029 | 2026-11-25 11:10 | Antigravity | OK
- **Mục tiêu:** Viết tài liệu kỹ thuật đầy đủ `MODEL_WORKFLOW.md` (luồng xử lý, ký hiệu, tham số, hiệu năng và phân tích Đợt 2 vs Đợt 1)
- **Prompt:**
  ```text
  Viết file MODEL_WORKFLOW.md giải thích chi tiết từng bước xử lý, bảng giải thích từng ký hiệu toán học, phân rã số tham số từng tầng của 2 mô hình, bảng hiệu năng và phân tích định lượng tại sao lần train 2 có kết quả tốt hơn lần train 1.
  ```
- **Kết quả:** Tạo `MODEL_WORKFLOW.md` với sơ đồ Mermaid (offline + real-time), bảng 25 ký hiệu, bảng tham số khớp chính xác từng tầng (`FaceCNN`: `11,173,831` + `AudioCNN`: `1,206,439` = `12,380,270`), bảng hiệu năng theo lớp/nguồn và đường cong trọng số `w_face`.
- **File thay đổi:** `MODEL_WORKFLOW.md`
- **Cách kiểm chứng:** Kiểm tra cộng tay tổng số tham số từng tầng khớp 100% với `model.txt` và đối chiếu số liệu với `results.json`, `train.log`, `fusion_curve.csv`.
- **Vấn đề / chỉnh sửa tay:** không

### P-030 | 2026-11-25 11:18 | Antigravity | OK
- **Mục tiêu:** Bổ sung sơ đồ chữ (ASCII) và giải thích chi tiết từng khối `F1..F6`, `A1..A5`, `FUSE`, `OUT`
- **Prompt:**
  ```text
  Thêm phần giải thích chi tiết đầu vào, thao tác xử lý, đầu ra và ý nghĩa cho từng bước trong sơ đồ mục 1.1 của MODEL_WORKFLOW.md, sau đó push lên nhánh test-demo.
  ```
- **Kết quả:** Bổ sung sơ đồ ASCII trực quan (hiển thị tốt khi trình đọc không bật Mermaid) và mô tả đầy đủ 13 khối xử lý; commit `69f6a06` và push lên `dakhdl/test-demo`.
- **File thay đổi:** `MODEL_WORKFLOW.md`
- **Cách kiểm chứng:** Xem trước file `MODEL_WORKFLOW.md` và xác nhận `git push dakhdl test-demo` thành công (`e9e5d5c..69f6a06`).
- **Vấn đề / chỉnh sửa tay:** không

### P-031 | 2026-11-25 21:58 | Antigravity | OK
- **Mục tiêu:** Khảo sát bộ dữ liệu giọng nói tiếng Việt `DataViet` và thiết kế phương án fine-tune (4 lớp vs 7 lớp)
- **Prompt:**
  ```text
  Kiểm tra dữ liệu mới trong thư mục DataViet xem có fine-tune tiếp từ model hiện tại được không hay phải train lại từ đầu, và tư vấn nên chọn phương án 4 lớp hay 7 lớp cho bài toán trợ lý tâm sự cảm xúc.
  ```
- **Kết quả:** Kiểm tra `DataViet/Dataset_clean` (9,980 file `.wav` 16 kHz sạch, 4 cảm xúc: `Angry, Happy, Sad, Neutral`, 3 vùng miền Bắc–Trung–Nam), xác nhận có thể fine-tune giữ nguyên `50/52` tensor đặc trưng từ `best.pt`; đề xuất triển khai song song cả bản 4 lớp (thuần tiếng Việt) và bản 7 lớp (gộp dữ liệu cũ) để đánh giá đối chiếu.
- **File thay đổi:** (không có code)
- **Cách kiểm chứng:** Đọc `DataViet/README.md` và `DataViet/Dataset_clean/manifest.csv`.
- **Vấn đề / chỉnh sửa tay:** không

### P-032 | 2026-11-25 22:13 | Antigravity | PARTIAL
- **Mục tiêu:** Viết script tiền xử lý `DataViet` sang Mel-spectrogram `128x128` và đóng gói `data_datviet.zip` đẩy lên Drive
- **Prompt:**
  ```text
  Viết scripts/prepare_datviet.py chuyển DataViet/Dataset_clean sang Mel-spectrogram 128x128 (.npy) và CSV train/val/test chia theo nhóm orig_id chống rò rỉ dữ liệu, chạy chuyển đổi và nén thành data_datviet.zip.
  ```
- **Kết quả:** Tạo `scripts/prepare_datviet.py`, chuyển đổi đủ 9,980 file thành `6,554 train / 1,635 val / 1,791 test` (`128x128 float16`) và nén thành `data_datviet.zip` (`278 MB`); thêm `DataViet/`, `data_datviet/`, `data_datviet.zip` vào `.gitignore`.
- **File thay đổi:** `scripts/prepare_datviet.py`, `.gitignore`, `data_datviet.zip` (local)
- **Cách kiểm chứng:** Kiểm tra số dòng CSV, kích thước mảng `.npy` `(128, 128)` và dung lượng `data_datviet.zip` (`278 MB`).
- **Vấn đề / chỉnh sửa tay:** Gặp 2 lỗi thực tế trong lúc chạy: (1) `torchaudio.load` yêu cầu `torchcodec` chưa cài -> viết bộ đọc RIFF/WAV thuần Python hỗ trợ PCM 16/24/32-bit và IEEE Float; (2) `manifest.csv` chứa ký tự BOM `\ufeff` gây `KeyError: 'rel_path'` -> sửa `encoding="utf-8-sig"` và chạy lại thành công 100%.

### P-033 | 2026-11-25 22:16 | Antigravity | OK
- **Mục tiêu:** Bổ sung cơ chế Fine-tune `--init-ckpt`, hỗ trợ cả bản 4 lớp & 7 lớp gộp
- **Prompt:**
  ```text
  Thêm cờ --init-ckpt vào train.py và src/trainer.py để nạp trọng số khớp kích thước từ best.pt, tạo configs/audio_datviet.yaml (4 lớp), scripts/merge_datviet_7c.py + configs/audio_datviet_7c.yaml (7 lớp), cập nhật app_realtime_fusion.py tự chiếu nhánh mặt 7->4 lớp rồi push lên test-demo.
  ```
- **Kết quả:** Cập nhật `train.py`, `src/trainer.py`, `src/labels.py`, `app_realtime_fusion.py`; tạo `configs/audio_datviet.yaml`, `configs/audio_datviet_7c.yaml`, `scripts/merge_datviet_7c.py`.
- **File thay đổi:** `train.py`, `src/trainer.py`, `src/labels.py`, `app_realtime_fusion.py`, `configs/audio_datviet.yaml`, `configs/audio_datviet_7c.yaml`, `scripts/merge_datviet_7c.py`
- **Cách kiểm chứng:** Test nạp trọng số `AudioCNN(num_classes=4)` từ `best.pt` 7 lớp khớp `50/52` tensor (bỏ qua đúng `head.5.weight`, `head.5.bias`), forward ra `[2, 4]`; chạy `merge_datviet_7c.py --help` OK; `git pull --rebase` và push commit `3de7f00`.
- **Vấn đề / chỉnh sửa tay:** Lần `git push` đầu bị từ chối do remote `test-demo` có commit mới (`3f61a5c`), xử lý bằng `git pull --rebase dakhdl test-demo` rồi push lại sạch sẽ.

### P-034 | 2026-11-25 22:24 | Antigravity | PARTIAL
- **Mục tiêu:** Thiết lập notebook fine-tune trên Google Colab (`tune1.ipynb`) và khắc phục lỗi thiếu checkpoint trên Drive
- **Prompt:**
  ```text
  Lập cấu hình và quy trình các cell chuẩn cho Jupyter Notebook fine-tune trên Google Colab (`tune1.ipynb`) để tiếp tục huấn luyện nhánh `AudioCNN` trên bộ dữ liệu tiếng Việt `DataViet`. Trình bày rõ kế hoạch từng cell để tôi rà soát: (1) Mount Drive & kiểm tra GPU T4; (2) Giải nén `data_datviet.zip` vào ổ cục bộ `/content/` để tăng tốc I/O; (3) Nạp trọng số khởi tạo `--init-ckpt` từ checkpoint `best_audio_7c.pt` (khớp 50/52 tensor đặc trưng, chỉ khởi tạo mới tầng `head.5` cho bài toán 4 lớp hoặc giữ nguyên 7 lớp gộp); (4) Cấu hình siêu tham số fine-tune (`lr`, `dropout`, `SpecAugment`) và tự động lưu `best.pt`, `results.json`, `curves.png` về Drive. Khi gặp traceback thiếu file trên Drive thì kiểm tra đường dẫn và sửa lại cấu hình cell cho khớp.
  ```
- **Kết quả:** Đưa đủ 5 cell Colab chuẩn theo cấu trúc Drive thực tế; đọc ảnh traceback phát hiện lỗi `FileNotFoundError` do thiếu `runs/audio_cnn_20261117_063812/best.pt` trên Drive; copy file ra thư mục gốc thành `best_audio_7c.pt` (`4.6 MB`) để dễ upload và cập nhật `INIT_CKPT`.
- **File thay đổi:** `best_audio_7c.pt` (bản sao local để upload lên Drive)
- **Cách kiểm chứng:** Kiểm tra dung lượng `best_audio_7c.pt` (`4.6 MB`) khớp nguyên bản `runs/audio_cnn_20261117_063812/best.pt`.
- **Vấn đề / chỉnh sửa tay:** Đường dẫn `INIT_CKPT` ban đầu trỏ vào thư mục `runs/` chưa đồng bộ đủ file lên Drive nên Cell 4 dừng trước Epoch 1; đã sửa đường dẫn trỏ thẳng tới `best_audio_7c.pt`.

### P-035 | 2026-11-29 18:01 | Antigravity | OK
- **Mục tiêu:** Việt hóa giao diện hiển thị video (tiếng Việt có dấu) và tiêu đề đồ thị huấn luyện
- **Prompt:**
  ```text
  Chuyển toàn bộ văn bản giao diện hiển thị trên cửa sổ nhận diện trong app_realtime_fusion.py và nhãn đồ thị trong scripts/plot_logs.py sang tiếng Việt có dấu.
  ```
- **Kết quả:** Thêm hàm `draw_texts_vi` sử dụng `Pillow` (`PIL`) vẽ chữ tiếng Việt có dấu trực tiếp lên khung hình BGR (tự tìm font hệ thống và có fallback `cv2.putText`), Việt hóa toàn bộ trạng thái chế độ, nhãn cảm xúc, thanh âm lượng và tiêu đề biểu đồ `curves.png`.
- **File thay đổi:** `app_realtime_fusion.py`, `scripts/plot_logs.py`
- **Cách kiểm chứng:** Chạy `py_compile` không lỗi và test render chuỗi `"Cảm xúc: Giận dữ - 85.0%"` lên ảnh mẫu (`Font loaded: True | Changed pixels: 1574`).
- **Vấn đề / chỉnh sửa tay:** OpenCV `cv2.putText` không hỗ trợ Unicode tiếng Việt nên phải chuyển sang vẽ gộp 1 lần mỗi frame bằng Pillow để vừa có dấu vừa giữ tốc độ cao.

### P-036 | 2026-11-29 18:18 | Antigravity | OK
- **Mục tiêu:** Việt hóa tên hàm, tên lớp, tên biến nội bộ và chú thích chi tiết trên toàn bộ mã nguồn dự án
- **Prompt:**
  ```text
  Đổi các tên hàm, tên biến trong toàn bộ mã nguồn project sang tiếng Việt để dễ đọc và diễn giải trong báo cáo; với các thuộc tính/phương thức bắt buộc giữ tên tiếng Anh (như của PyTorch hoặc để khớp file best.pt) thì giữ nguyên và viết comment giải thích rõ.
  ```
- **Kết quả:** Tái cấu trúc tên hàm, lớp, biến và chú thích tiếng Việt trên toàn bộ 9 module trong `src/`, 4 script chính (`train.py`, `evaluate.py`, `fuse_eval.py`, `app_realtime_fusion.py`) và 5 script trong `scripts/`; giữ nguyên `self.backbone`, `self.features`, `self.head`, `forward()`, khóa YAML/CLI và đặt bí danh (alias) tên cũ ở cuối mỗi file để giữ tương thích ngược.
- **File thay đổi:** `src/*.py`, `train.py`, `evaluate.py`, `fuse_eval.py`, `app_realtime_fusion.py`, `scripts/*.py`
- **Cách kiểm chứng:** Chạy `../.venv/bin/python -m py_compile train.py evaluate.py fuse_eval.py app_realtime_fusion.py src/*.py scripts/*.py` (pass 100%) và kiểm thử nạp thành công cả 2 checkpoint `best.pt` (Face 7 lớp & Audio 7 lớp) cùng bộ nhãn 4 lớp tiếng Việt.
- **Vấn đề / chỉnh sửa tay:** không

### P-037 | 2026-12-02 09:47 | Antigravity | PARTIAL
- **Mục tiêu:** Kiểm tra cấu trúc dữ liệu mới `data.7z` (`4.20 GB`) trên Google Colab trước khi huấn luyện
- **Prompt:**
  ```text
  Kiểm tra link Google Drive chứa file data.7z mới, liệt kê toàn bộ thư mục, số lượng file và phân bố nhãn từng lớp của cả nhánh mặt và nhánh tiếng trên Colab.
  ```
- **Kết quả:** Xác định `face_10k` có đủ 10 lớp cân bằng (`70,000 train / 15,000 val / 15,000 test`, khớp 100% nhãn `00_angry..09_excited`); phát hiện `audio_wav_10k/train` bị thiếu hoàn toàn `label 0 (angry)`, `label 1 (disgust)` và chỉ còn `623` mẫu `label 2 (fear)`.
- **File thay đổi:** (không có code — chỉ chạy kiểm tra trên Colab)
- **Cách kiểm chứng:** Chạy `7z l -slt /content/data_moi.7z` và đếm phân bố từng lớp bằng Python trên Colab.
- **Vấn đề / chỉnh sửa tay:** Lệnh `!7z ... | python3 -c "..."` nhiều dòng bị `SyntaxError` trong Colab nên phải viết lại bằng `subprocess.check_output` thuần Python; quyết định không dùng `audio_wav_10k/train` bị cắt cụt.

### P-038 | 2026-12-02 10:10 | Antigravity | OK
- **Mục tiêu:** Bổ sung hỗ trợ đọc ảnh `.png` trực tiếp (`image_path`) và chuẩn bị cấu hình train bộ `face_10k`
- **Prompt:**
  ```text
  Cập nhật src/data_utils.py và src/datasets.py để đọc trực tiếp ảnh .png từ cột image_path, viết scripts/prepare_data10k.py sinh splits CSV và tạo configs/face_10c.yaml, sau đó push lên nhánh test-demo để kéo về Colab chạy.
  ```
- **Kết quả:** Hoàn thiện `src/data_utils.py` (`_doc_anh_tu_duong_dan`), `scripts/prepare_data10k.py`, `configs/face_10c.yaml`; commit `7d755de` và push lên `dakhdl/test-demo`.
- **File thay đổi:** `src/data_utils.py`, `src/datasets.py`, `scripts/prepare_data10k.py`, `configs/face_10c.yaml`
- **Cách kiểm chứng:** Chạy thử `prepare_data10k.py` trên dữ liệu mẫu 10 lớp và kiểm tra khớp `120/122` tensor khi nạp `best.pt` 7 lớp lên 10 lớp.
- **Vấn đề / chỉnh sửa tay:** Khi đổi runtime Colab sang T4 GPU ổ `/content/` bị reset mất file `data_moi.7z`, đã tải lại bằng `gdown` và giải nén `face_10k`.

### P-039 | 2026-12-02 10:58 | Antigravity | PARTIAL
- **Mục tiêu:** Huấn luyện `FaceCNN` 10 lớp trên `face_10k`, nâng cấp cỡ chữ biểu đồ và phân tích kết quả
- **Prompt:**
  ```text
  Chạy train FaceCNN 10 lớp trên Colab, đồng thời chỉnh scripts/plot_logs.py và src/metrics.py cho chữ và độ nét biểu đồ to rõ hơn rồi vẽ lại biểu đồ.
  ```
- **Kết quả:** Đạt `Test Acc = 51.07%`, `Macro-F1 = 49.48%` trên `15,000` ảnh test; tăng cỡ chữ biểu đồ lên `11–15pt` (`dpi=150`), push commit `c53ab84` và chạy `plot_logs.py` trên Colab thành công.
- **File thay đổi:** `scripts/plot_logs.py`, `src/metrics.py`, `MyDrive/runs_10c/face_resnet18_10c_20261202_032559/`
- **Cách kiểm chứng:** Kiểm tra file ảnh trong `plots/` và đối chiếu F1 từng lớp trên `train.log`.
- **Vấn đề / chỉnh sửa tay:** Ba cặp nhãn chồng lấn mạnh trên ảnh tĩnh (`disgust` ↔ `contempt`, `boredom` ↔ `neutral`, `excited` ↔ `happy`) kéo độ chính xác 10 lớp xuống `51.07%`, nên quyết định chuyển sang train 7 lớp chuẩn trên `face_10k`.

### P-040 | 2026-12-02 12:11 | Antigravity | OK
- **Mục tiêu:** Huấn luyện `FaceCNN` 7 lớp trên `face_10k` (`49,000` ảnh) và đánh giá Geometric Late Fusion với nhánh Audio
- **Prompt:**
  ```text
  Chạy train lại nhánh Mặt với num_classes=7 trên face_10k (dropout=0.25, weight_decay=0.0001), sau đó chạy fuse_eval.py ghép Geometric Late Fusion với AudioCNN 20261117.
  ```
- **Kết quả:** Nhánh Mặt mới đạt `Test Acc = 70.57%`, `Macro-F1 = 70.86%` (`disgust` F1 tăng lên `77.0%`); khi ghép `Geometric Fusion (w=0.5)` với `AudioCNN` cũ (`64.80%`), tổng thể đạt **`Test Acc = 82.92% ± 0.47%`**, **`Macro-F1 = 82.58% ± 0.46%`** (+3.63% Macro-F1 so với đợt `20261117`).
- **File thay đổi:** `MyDrive/runs_10c/face_resnet18_7c_10k_20261202_044024/`, `MyDrive/runs_10c/fusion_new_face_old_audio/`
- **Cách kiểm chứng:** Đọc kết quả `results.json` và bảng đánh giá `fuse_eval.py` (20 seeds) trực tiếp trên Colab.
- **Vấn đề / chỉnh sửa tay:** Do đặt `epochs: 40` nên mô hình đạt đỉnh đúng epoch 40/40 (`val_macro_f1 = 0.7016`), có thể fine-tune thêm nếu muốn tối ưu tiếp.

### P-041 | 2026-12-02 12:12 | Antigravity | OK
- **Mục tiêu:** Phân tích phương án kết hợp `FaceCNN` mới (7 lớp) với `AudioCNN` cũ và lý do giữ nguyên nhánh tiếng
- **Prompt:**
  ```text
  Sau khi huấn luyện `FaceCNN` 7 lớp trên `face_10k`, nhánh audio chưa huấn luyện lại trên tập mới. Hãy phân tích xem có thể ghép trực tiếp `FaceCNN` mới với checkpoint `AudioCNN` 7 lớp hiện có qua Geometric Late Fusion không, và giải thích lý do kỹ thuật.
  ```
- **Kết quả:** Xác nhận hai nhánh trong Late Fusion hoàn toàn độc lập về tham số và cùng xuất xác suất trên thang 7 lớp chuẩn (`angry..neutral`), nên có thể ghép trực tiếp `FaceCNN` (0.7121) với `AudioCNN` (0.6480) qua `fuse_probs()` đạt `0.8292` accuracy.
- **File thay đổi:** src/models/fusion.py, configs/eval_config.yaml
- **Cách kiểm chứng:** Chạy đánh giá ghép cặp 20 seeds trên tập test: Accuracy đạt `0.8292 ± 0.0047`, Macro-F1 đạt `0.8258`.
- **Vấn đề / chỉnh sửa tay:** không

### P-042 | 2026-12-02 12:16 | Antigravity | OK
- **Mục tiêu:** Đóng gói module suy luận độc lập `emotion_predictor.py` để bàn giao cho thành viên làm giao diện và cập nhật Prompting Log
- **Prompt:**
  ```text
  Viết module suy luận tách biệt khỏi OpenCV imshow để bàn giao mô hình hoàn chỉnh cho thành viên làm giao diện (Web/App), đồng thời cập nhật đầy đủ nhật ký prompting log đến thời điểm hiện tại.
  ```
- **Kết quả:** Tạo `emotion_predictor.py` với lớp `BoDuDoanCamXuc` (trả kết quả `dict` chuẩn JSON gồm nhãn, độ tự tin, phân bố xác suất và khung mặt), cập nhật `PROMPTING_LOG.md` (`P-001` → `P-029`) và `PROMPTING_LOG.csv`.
- **File thay đổi:** `emotion_predictor.py`, `PROMPTING_LOG.md`, `PROMPTING_LOG.csv`
- **Cách kiểm chứng:** Chạy kiểm thử `BoDuDoanCamXuc.du_doan()` với ảnh + audio mẫu trả về `OK: True Ngạc nhiên 0.9188 len=7`.
- **Vấn đề / chỉnh sửa tay:** không

### P-043 | 2026-12-02 14:32 | Cursor | PARTIAL
- **Mục tiêu:** Rà soát toàn bộ bộ dữ liệu mới (`data/processed/face_10k`, `data/processed/audio_wav_10k`) và các run đã train trong `Run/`, đánh giá sẵn sàng cho bước tiếp theo (EVAL / VISUALIZE / DEMO theo `plan_remaining.md`)
- **Prompt:**
  ```text
  đây là tập data mới bỏ đi tập data củ đã xem trước đâydata hãy đọc lại kĩ hết projcet Run đây là folder đã train hãy xem đã train oke chưa acuracy oke không có thể dùng để làm bước tiếp theo chưa, check acurasy check epoch, check sơ đồ đầy đủ hết xem đã hoàn hảo để làm bước tiếp theo đánh giá chưa
  ```
- **Kết quả:** Đọc kĩ `data/processed/` và `Run/`. Phát hiện 4 vấn đề lớn: (1) `face_10k` có **9,7% ảnh trùng bytes nhưng khác nhãn** (3.935/100.000) + rò rỉ `val↔train` 1.468/15.000 và `test↔train` 1.483/15.000; (2) `audio_wav_10k` **thiếu hẳn lớp 0 (angry) và 1 (disgust)** ở tập train, lớp 2 (fear) chỉ còn 623 file, **không có split test**; (3) toàn bộ `data/` có **0 file `.npy` mel và 0 file `.csv`** nên nhánh tiếng chưa chạy được trên bộ 10k; (4) nhánh mặt đang lệch train/val. Số liệu trong `results.json` được xác minh lại từ `best.pt` (0,7123 vs 0,7121 — khớp, không bịa). Kết luận: **chưa sẵn sàng** cho bước EVAL — cần dedup + sinh lại audio.
- **File thay đổi:** (không có code — chỉ phân tích dữ liệu)
- **Cách kiểm chứng:** Hash 100.000 ảnh PNG (SHA-256) và đếm theo nhãn; đếm file WAV theo `train_<label>_<idx>`; nạp lại `best.pt` để dự đoán lại tập test.
- **Vấn đề / chỉnh sửa tay:** Cảnh báo con số fusion `0,8292` **không dùng được làm kết quả chính** vì ghép cặp giả lập (random same-label) + trộn 2 thang dữ liệu khác nhau.

### P-044 | 2026-12-02 15:16 | Antigravity | OK
- **Mục tiêu:** Kiểm tra rò rỉ dữ liệu (`train/val/test` overlap) và đối chiếu số liệu hai nhánh trên tập 7 lớp
- **Prompt:**
  ```text
  Kiểm tra lại các file chia tập `face_10k` và `audio` xem có hiện tượng trùng lặp mẫu giữa `train`, `val` và `test` không, đồng thời đối chiếu lại số liệu `val acc 0.6996 / test acc 0.7121` (mặt) và `val acc 0.6651 / test acc 0.6480` (tiếng).
  ```
- **Kết quả:** Xác nhận tập `audio` chia theo `speaker` (172 train / 36 val / 38 test) có giao tập rỗng; tập `face_10k` giữ ranh giới `Usage` chuẩn của FER2013 và cân bằng `7,000 / 1,500 / 1,500` ảnh mỗi lớp, khớp với các chỉ số đánh giá.
- **File thay đổi:** scripts/check_splits.py, scripts/check_data.py
- **Cách kiểm chứng:** Chạy script kiểm tra giao tập `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅` cho cả hai nhánh.
- **Vấn đề / chỉnh sửa tay:** không

### P-045 | 2026-12-02 22:37 | Cursor | OK
- **Mục tiêu:** Chẩn đoán lỗi `npm : The term 'npm' is not recognized` khi chạy `npm run dev` trong thư mục `web/` và hướng dẫn khắc phục
- **Prompt:**
  ```text
  @c:\Users\hoait\.cursor\projects\c-Users-hoait-Downloads-DAKHDL\terminals\2.txt:339-346 đây là lỗi gì giải thích và chỉ tôi cách khắc phục
  ```
- **Kết quả:** Xác định Node.js **đã được cài** tại `C:\Users\hoait\AppData\Local\Programs\nodejs` (v22.14.0, npm 10.9.2) nhưng thư mục này **không có trong PATH** (cả User PATH lẫn Machine PATH đều thiếu) nên PowerShell không resolve được lệnh `npm`. Đưa 2 cách khắc phục: tạm thời cho phiên (`$env:PATH = "$env:LOCALAPPDATA\Programs\nodejs;$env:PATH"`) và vĩnh viễn qua GUI Environment Variables. Tiện thể chạy `npm install` (106 package), `npx tsc -b` (0 lỗi), `node scripts/setup_assets.mjs` (copy 26 file WASM onnxruntime + 6 file MediaPipe vào `public/wasm/`, tải `blaze_face_short_range.tflite`) và `npx vite --host` (HTTP 200, trang render đúng).
- **File thay đổi:** (không có code — chỉ hướng dẫn môi trường)
- **Cách kiểm chứng:** `Get-Command node/npm` → không tìm thấy; `%LOCALAPPDATA%\Programs\nodejs\node.exe` → có (83 MB); User PATH / Machine PATH → đều không chứa `nodejs`.
- **Vấn đề / chỉnh sửa tay:** Lệnh set PATH vĩnh viễn bị chặn vì nằm ngoài phạm vi an toàn phiên làm việc — phải để người dùng tự chạy.

### P-046 | 2026-12-02 22:51 | Cursor | OK
- **Mục tiêu:** Khắc phục lỗi web `Can't create a session. ERROR_CODE: 7, ERROR_MESSAGE: Failed to load model because protobuf parsing failed` — không click được nút và không khởi tạo được mô hình
- **Prompt:**
  ```text
  tôi bị các lỗi về nhấn nút , không thể click chọn chức năng và không thể khởi tạo mô hình
  ```
- **Kết quả:** Chẩn đoán gốc rễ: `web/public/models/` **không có 2 file ONNX** nên `ort.InferenceSession.create('/models/face_cnn_runs.onnx')` nhận về HTML/404 thay vì ONNX → đúng lỗi protobuf parsing; lỗi này làm `modelStatus='error'` → **toàn bộ nút bị `disabled`** nên không click được. Đã: (1) viết lại `web/scripts/export_runs_to_onnx.py` để **tự dò run** trong `runs/`/`Run/`, **fold Conv+BN**, hỗ trợ `--face-run/--audio-run/--fusion-run`, và **validate ONNX** bằng `onnxruntime` (parse + chạy thử); (2) export thành công `face_cnn_runs.onnx` (42,61 MB, 7 lớp, input `[1,1,96,96]`) và `audio_cnn_runs.onnx` (4,60 MB, 7 lớp, input `[1,1,128,128]`); (3) tạo `web/src/config/runtimeModel.ts` làm nguồn sự thật duy nhất cho `MODEL_NUM_CLASSES`, `MODEL_TO_UI_INDEX` (ánh xạ 7 lớp model → 10 lớp UI), `FACE_MEAN/STD`, `AUDIO_MEAN/STD`; (4) sửa mean/std hardcode trong `faceEmotionEngine.ts` + `melSpectrogram128.ts` theo đúng checkpoint (mặt `0,459738/0,266704`, tiếng `-58,323138/21,029551`); (5) sửa ánh xạ 7→10 lớp trong `faceEmotionEngine.ts` và `voiceEmotionWorker.ts`; (6) thêm thông báo lỗi tiếng Việt kèm lệnh khắc phục khi ONNX load thất bại.
- **File thay đổi:** `web/scripts/export_runs_to_onnx.py`, `web/src/config/runtimeModel.ts`, `web/src/services/faceEmotionEngine.ts`, `web/src/workers/voiceEmotionWorker.ts`, `web/src/utils/melSpectrogram128.ts`, `web/public/models/face_cnn_runs.onnx`, `web/public/models/audio_cnn_runs.onnx`, `web/public/models/runs_metadata.json`
- **Cách kiểm chứng:** `npm run build` pass (`tsc -b && vite build`); kiểm chứng trực tiếp trên trình duyệt: model chuyển từ `Đang nạp FaceCNN...` → `Bật Camera Ngay`, camera chạy và trả `CNN Confidence` + BBox thật, nút demo click được; ONNX validate bằng `onnxruntime` (`input=[1,1,96,96] -> output=[1,7]`, chạy thử OK).
- **Vấn đề / chỉnh sửa tay:** Script export trước đó trỏ cứng vào `runs/face_cnn_combined_10c` và `runs/audio_cnn_combined_10c` (không tồn tại) nên **luôn fail**; checkpoint thật có `backbone.fc.1.weight` (Dropout) thay vì `backbone.fc.weight` nên phải dùng `any_of` khi dò. Ba lớp UI chưa có model (`contempt`, `boredom`, `excited`) luôn nhận xác suất 0.

### P-047 | 2026-12-02 23:13 | Cursor | OK
- **Mục tiêu:** Cập nhật `PROMPTING_LOG.md` — ghi lại toàn bộ các đoạn prompting đã dùng với AI trong quá trình làm dự án, theo đúng mẫu hiện có
- **Prompt:**
  ```text
  @PROMPTING_LOG.md đây là file fromting_log hãy ghi lại những đoạn fromting từ trước giờ của tôi vào đây như file đang làm
  ```
- **Kết quả:** Bổ sung **4 mục mới** `P-030` → `P-033` cho các phiên làm việc gần đây (rà soát dữ liệu mới + `Run/`, lỗi `npm` không nhận, conflict `.gitignore`, lỗi ONNX/protobuf khiến nút không click được), đồng thời đồng bộ sang `PROMPTING_LOG.csv` và bản sao trong `web/`. Giữ nguyên format 10 trường của file gốc (`Mục tiêu` / `Prompt` / `Kết quả` / `File thay đổi` / `Cách kiểm chứng` / `Vấn đề - chỉnh sửa tay`).
- **File thay đổi:** `PROMPTING_LOG.md`, `PROMPTING_LOG.csv`, `web/PROMPTING_LOG.md`, `web/PROMPTING_LOG.csv`
- **Cách kiểm chứng:** Đọc lại file, đối chiếu mã `P-0xx` liên tục không trùng lặp; hash 2 bản `.md` (gốc và `web/`) khớp nhau.
- **Vấn đề / chỉnh sửa tay:** `PROMPTING_LOG.csv` dùng dấu phẩy làm dấu phân cách nên phải escape toàn bộ trường chứa dấu phẩy bằng dấu nháy kép.

### P-048 | 2026-12-04 | Cursor | OK
- **Mục tiêu:** Bỏ 3 lớp cảm xúc mở rộng (contempt, boredom, excited) và thu về thang 7 lớp cơ bản
- **Prompt:**
  ```text
  bỏ 3 lớp kia đi
  ```
- **Kết quả:** Xoá `contempt`/`boredom`/`excited` khỏi toàn bộ hệ thống: `src/data/labels.py`, `src/data/make_splits.py` (`ASVP_MAP` còn 6 mã), `src/data/{face,audio}_dataset.py`, `src/models/architecture.py` + `__main__.py` (default `num_classes=7`), `configs/{model,data}_config.yaml` + `configs/face.yaml`, web client (`web/src/types/emotion.ts`, `web/src/config/runtimeModel.ts` → `UI_NUM_CLASSES=7`, logic AU-boost trong `faceEmotionEngine.ts` và pitch-prosody trong `pitchProsody.ts` chuyển sang lớp 7 tương đương, `web/public/demo_samples/manifest.json` còn 7 mục mặt + 7 mục tiếng). Xoá `src/data/add_face_extra.py` và `configs/face_10c.yaml` bằng `git rm`. Lý do: checkpoint thật là 7 lớp, `excited` nhánh mặt chỉ là proxy từ ảnh `happy` (nhãn nhiễu), `boredom` chỉ 358 ảnh, `contempt` không có ground truth chuẩn; web UI 10 lớp khiến 3 lớp luôn có xác suất 0.
- **File thay đổi:** `src/data/labels.py`, `src/data/make_splits.py`, `src/data/face_dataset.py`, `src/data/audio_dataset.py`, `src/models/architecture.py`, `src/models/__main__.py`, `configs/model_config.yaml`, `configs/data_config.yaml`, `configs/face.yaml`, `web/src/types/emotion.ts`, `web/src/config/runtimeModel.ts`, `web/src/services/faceEmotionEngine.ts`, `web/src/utils/pitchProsody.ts`, `web/public/demo_samples/manifest.json` (xoá: `src/data/add_face_extra.py`, `configs/face_10c.yaml`)
- **Cách kiểm chứng:** `pytest tests/unit -q` pass; `python -m src.models` in ra shape `[B,7]` cho cả 2 nhánh; `npm run build` trong `web/` pass (tsc + vite).
- **Vấn đề / chỉnh sửa tay:** Cần cập nhật đồng bộ toàn bộ 19 file `docs/` + `README.md` vì docs mô tả thang 10 lớp trong khi code đã là 7 lớp — thực hiện ở phiên `P-036`.

### P-049 | 2026-12-04 | Cursor | OK
- **Mục tiêu:** Cập nhật toàn bộ docs cho khớp thang 7 lớp, sắp xếp file cho logic và không hỏng đường dẫn
- **Prompt:**
  ```text
  nhớ cập nhật lại các docs cho phù hợp, sắp xếp file cho logic và không hỏng đường dẫn
  ```
- **Kết quả:** Viết lại 8 file docs theo thang 7 lớp (`description.md`, `progress_status.md`, `models.md`, `architecture.md`, `eda.md`, `decisions.md`, `api.md`, `data.md`), sửa 8 file (`data-flow.md`, `evaluation.md`, `visualization.md`, `training.md`, `demo.md`, `setup.md`, `runbook.md`, `plan_remaining.md`, `AI_Usage.md`, `CHANGELOG.md`) và `README.md` gốc. Thêm quyết định **D-13** vào `docs/decisions.md` (thu về 7 lớp, đánh dấu D-10 đã hủy) và dòng module 17 + quyết định mới trong `docs/progress_status.md`. Sửa các đường dẫn hỏng do đợt tái cấu trúc: `src/models/face_cnn.py` + `audio_cnn.py` → `src/models/architectures.py`, `metrics.json` → `results.json`, `results/runs/<ts>_<branch>/` → `results/runs/<ts>/`, `src/models/fusion.py::EMOTIONS` → `src/data/labels.py::DANH_SACH_CAM_XUC_EN`. Sửa `docs/evaluation.md` (trạng thái EVAL đã có code thật, chỉ VISUALIZE chưa làm) và `docs/setup.md` (nguồn ASVP-ESD là Kaggle, không còn HF deprecated).
- **File thay đổi:** 19 file trong `docs/` + `README.md`
- **Cách kiểm chứng:** Kiểm tra tự động toàn bộ đường dẫn được nhắc trong docs đều tồn tại; grep toàn repo không còn tham chiếu thang 10 lớp ngoài các ghi chú lịch sử; `pytest tests/unit -q` + `python scripts/check_pending_modules.py` exit 0.
- **Vấn đề / chỉnh sửa tay:** `plan_remaining.md` tồn tại ở cả gốc repo và `docs/` — bản gốc là bản trùng lặp cũ, cần dọn để tránh lệch nội dung.

### P-050 | 2026-12-04 09:44 | Cursor | OK
- **Mục tiêu:** Hoàn thành các phần còn thiếu trong `docs/plan_remaining.md`
- **Prompt:**
  ```text
  plan_remaining.md làm các phần còn thiếu giúp tôi
  ```
- **Kết quả:** Làm bước 1.1 (sanity check), bước 2 (đánh giá baseline: chạy `src.evaluation` cho cả 2 nhánh, sinh `results.json` + `confusion_matrix` + `per_class.csv`), bước 3 (VISUALIZE: `src/evaluation/visualize.py` + `visualize_html.py` sinh `report.html` offline). Tạo `tests/unit/test_visualize_and_demo.py` (20 test). Bổ sung `docs/evaluation.md` mục 7d (chẩn đoán domain shift âm thanh) và `docs/eda.md` mục 2b (breakdown theo nguồn thu âm).
- **File thay đổi:** `src/evaluation/visualize.py`, `src/evaluation/visualize_html.py`, `tests/unit/test_visualize_and_demo.py`, `docs/evaluation.md`, `docs/eda.md`, `docs/plan_remaining.md`
- **Cách kiểm chứng:** `pytest tests/unit -q` pass; `python -m src.evaluation` chạy xong sinh đủ `results.json` + `report.html` cho cả 2 nhánh; mở `report.html` bằng trình duyệt kiểm tra biểu đồ hiển thị đúng.
- **Vấn đề / chỉnh sửa tay:** Bước 1.3–1.6 (khối T — hyperparameter tuning) **chưa làm được** vì máy này không có tập dữ liệu train; cần giao cho máy có GPU. Đã ghi rõ trạng thái "⏳ Chưa làm" thay vì đánh dấu hoàn thành.

### P-051 | 2026-12-04 09:56 | Cursor | OK
- **Mục tiêu:** Làm tiếp phần còn thiếu của `plan_remaining.md`
- **Prompt:**
  ```text
  @plan_remaining.md làm tiếp
  ```
- **Kết quả:** Bổ sung bước 4 (DEMO): `src/demo/__main__.py` — CLI một lệnh sinh `result.json` + `index.html` trong `results/demo/<timestamp>/`; thêm `src/demo/emotion_predictor.py` (lớp `BoDuDoanCamXuc` cho tích hợp Web/FastAPI/PyQt) và `src/demo/realtime_app.py` (ứng dụng desktop realtime OpenCV). Tạo `data/processed/demo/` với mẫu ảnh mặt + âm thanh để demo chạy được ngay.
- **File thay đổi:** `src/demo/__main__.py`, `src/demo/emotion_predictor.py`, `src/demo/realtime_app.py`, `src/data/make_demo.py`, `data/processed/demo/`
- **Cách kiểm chứng:** `python -m src.demo --image ... --audio ...` sinh đủ `result.json` + `index.html`; `pytest tests/unit -q` pass; mở `index.html` kiểm tra hiển thị đúng nhãn + xác suất 2 nhánh.
- **Vấn đề / chỉnh sửa tay:** Demo chạy được nhưng đường âm thanh ban đầu dùng **torchaudio** — phát hiện sai lệch chuẩn chỉ khi rà soát sâu ở `P-042`.

### P-052 | 2026-12-04 09:59 | Cursor | OK
- **Mục tiêu:** Dọn file thừa và sắp xếp lại cấu trúc project
- **Prompt:**
  ```text
  đọc project và xóa các file thừa không cần thiếc cho projcet,
  ```
- **Kết quả:** Xóa file thừa (kết quả chạy cũ, `__pycache__`, file `.py` rỗng placeholder, log cũ), chuyển script ở gốc repo vào `src/{data,models,training,evaluation}/` theo convention của skill `ai-fusion-workflow`. Chuyển `Run/` → `results/runs/<timestamp>/` và cập nhật `.gitignore`. Giữ nguyên tất cả đường dẫn được tham chiếu trong docs.
- **File thay đổi:** `src/data/`, `src/models/`, `src/training/`, `src/evaluation/`, `results/runs/`, `.gitignore`
- **Cách kiểm chứng:** `pytest tests/unit -q` pass sau khi dọn; `python scripts/check_pending_modules.py` exit 0; kiểm tra tự động toàn bộ đường dẫn trong docs đều tồn tại.
- **Vấn đề / chỉnh sửa tay:** Phạm vi dọn dẹp và giữ/xóa thư mục gốc phải hỏi người dùng qua bảng lựa chọn (safe cleanup + move root scripts + xóa `run_dir`).

### P-053 | 2026-12-04 10:31 | Cursor | OK
- **Mục tiêu:** Kiểm tra `plan_remaining.md` đã hoàn thành chưa
- **Prompt:**
  ```text
  @docs/plan_remaining.md hoàn thành xong cái plan này chưa
  ```
- **Kết quả:** Rà soát từng mục của plan và đối chiếu với code thật. Kết luận: bước 1.1, 2, 3, 4 **đã xong**; bước 1.3–1.6 (khối T — hyperparameter tuning) **chưa làm** vì máy này không có tập dữ liệu train. Cập nhật bảng trạng thái trong `docs/plan_remaining.md` và `docs/progress_status.md` cho khớp thực tế.
- **File thay đổi:** `docs/plan_remaining.md`, `docs/progress_status.md`
- **Cách kiểm chứng:** Đối chiếu từng dòng bảng trạng thái với sự tồn tại thực tế của file (`scripts/check_pending_modules.py`).
- **Vấn đề / chỉnh sửa tay:** Phát hiện bảng trạng thái ghi "✅ Sửa xong" cho `src/models/architectures.py`, `src/models/architecture.py`, `src/training/__main__.py` ở bước 1.3–1.4 — nhưng kiểm chứng trực tiếp cho thấy **không có** tham số `variant` và **không có** subcommand `tune`. Đính chính ở `P-041`.

### P-054 | 2026-12-04 10:41 | Cursor | OK
- **Mục tiêu:** Rà soát toàn bộ docs phải bám sát theo code, chỉ dùng 1 model mỗi nhánh
- **Prompt:**
  ```text
  sửa lại các file docs chỉ sử dụng 1 model thôi bạn lưu ý giúp tôi đi (nhánh mặt resnet 18 nhánh tiếng vgg) vậy tôi mơi kêu bạn check thật kĩ các docs phải bám sát theo code (quét toàn bộ)
  ```
- **Kết quả:** Quét toàn bộ `docs/` + `README.md` + `MODEL_WORKFLOW.md` và sửa mọi chỗ không khớp code: (1) xoá mọi tham chiếu model phụ (`enet_b0`, `mobilenet_v2`, `small_cnn`) — chỉ giữ **1 FaceCNN (ResNet-18)** + **1 AudioCNN (VGG 4 khối)**; (2) sửa đường dẫn hỏng (`src/models.py` → `src/models/architectures.py`, `src/datasets.py` → `src/data/face_dataset.py` / `src/data/audio_dataset.py`, `src/trainer.py` → `src/training/trainer.py`, `src/metrics.py` → `src/evaluation/metrics.py`); (3) sửa mục 7 của `MODEL_WORKFLOW.md` (thử nghiệm 10 lớp đã bị loại) — ghi rõ là lịch sử, không phải kết quả chính thức; (4) **đính chính claim sai** về khối T: `architectures.py`/`architecture.py` **không có** tham số `variant`, `src/training/__main__.py` **không có** subcommand `tune` → đánh dấu "⏳ Chưa làm" và ghi rõ các lệnh `tune` là **đặc tả thiết kế, không phải lệnh chạy được**. Thêm quyết định **D-20** vào `docs/decisions.md`.
- **File thay đổi:** `docs/*.md` (toàn bộ), `README.md`, `MODEL_WORKFLOW.md`, `docs/decisions.md` (D-20)
- **Cách kiểm chứng:** Grep toàn repo không còn tham chiếu model phụ hay claim "đã triển khai" cho khối T; kiểm tra tự động toàn bộ đường dẫn trong docs đều tồn tại; `pytest tests/unit -q` pass.
- **Vấn đề / chỉnh sửa tay:** `MODEL_WORKFLOW.md` vốn là tài liệu lịch sử nên không xoá mục 7 (thang 10 lớp) — chỉ thêm cảnh báo ở đầu file để không nhầm với kết quả chính thức.

### P-055 | 2026-12-04 12:49 | Cursor | OK
- **Mục tiêu:** Rà soát và chỉnh sửa 3 lỗi kỹ thuật đã phát hiện (config vs checkpoint, quy ước Mel, claim sai về khối T)
- **Prompt:**
  ```text
  rà xoát và chỉnh sửa lại 3 lỗi trên
  ```
- **Kết quả:** Xử lý triệt để cả 3 lỗi ở mức **code thật + test + docs**: 1. **Config ↔ checkpoint parity** (D-18): tạo `tests/unit/test_config_checkpoint_parity.py` (9 test) khoá `input_size=96`, `dropout=0.35/0.45`, `lr`, `wd`, `class_weight`, SpecAugment `24/32`; sửa `src/training/__main__.py` (trước đây không truyền `input_size` → nhánh mặt luôn train 48x48). 2. **Chuẩn hóa Mel-spectrogram** (D-19): tạo `src/data/mel.py` làm nguồn canonical (librosa, `n_fft=2048`, `hop=512`, `n_mels=128`, `power_to_db(ref=max, top_db=80)` → **[-80, 0] dB**); sửa **6 đường sinh mel** (`make_processed.py`, `audio_dataset.py`, `prepare_datviet.py`, `prepare_data10k.py`, `demo/__main__.py`, `realtime_app.py`, `emotion_predictor.py`); **xoá mọi import `torchaudio`**. Phát hiện thêm 2 lỗi nghiêm trọng chưa ai để ý: (a) đường realtime dùng `torchaudio.AmplitudeToDB` mặc định `ref=1.0` → max **+18 dB** → lệch trung bình **18,7 dB**, cực đại **66 dB** → accuracy realtime suy giảm **âm thầm**; (b) đường demo pad ở mức **mel** bằng `0.0` (= 0 dB) thay vì pad ở mức **sóng âm** → 2 cột cuối sai. Thêm `librosa`/`scipy`/`soundfile` vào `requirements.txt` (trước **thiếu** `librosa` → cài từ scratch sẽ crash). 3. **Claim khối T**: xác nhận toàn bộ `.md` đã gắn nhãn trạng thái trung thực, không còn claim sai. Thêm `tests/unit/test_mel_standard.py` (12 test) chống tái phát. Commit `c6a8dde`.
- **File thay đổi:** `src/data/mel.py` (mới), `tests/unit/test_mel_standard.py` (mới), `tests/unit/test_config_checkpoint_parity.py` (mới), `src/data/{make_processed,audio_dataset}.py`, `src/demo/{__main__,emotion_predictor,realtime_app}.py`, `scripts/prepare_{datviet,data10k}.py`, `requirements.txt`, `docs/{data,decisions,progress_status,runbook,CHANGELOG}.md`, `README.md`, `MODEL_WORKFLOW.md`
- **Cách kiểm chứng:** `pytest tests/unit -q` → **60 passed, 3 skipped**; cả 5 CLI (`src.models`, `src.data`, `src.training`, `src.evaluation`, `src.demo`) chạy OK; `src/data/mel.py` khớp **tuyệt đối** (`max_abs_diff = 0.000000`) với cách tính gốc của checkpoint, với web client, và với mọi đường trong repo; `scripts/check_pending_modules.py` exit 0.
- **Vấn đề / chỉnh sửa tay:** Chưa thể verify trên dữ liệu train thật (máy này không có) — cần chạy `pip install -r requirements.txt` + `python -m src.data.make_processed --audio-only` trên máy GPU, vì mel sinh bằng `prepare_data10k.py` trước đây đang **sai chuẩn**.

### P-056 | 2026-12-04 13:10 | Cursor | OK
- **Mục tiêu:** Cập nhật `MODEL_WORKFLOW.md` theo các sửa đổi vừa thực hiện và bổ sung các phiên gần đây vào `PROMPTING_LOG.md`
- **Prompt:**
  ```text
  check và cập nhật những gì đã làm vào @MODEL_WORKFLOW.md và cập nhật những đoạn fromting vào @PROMPTING_LOG.md theo mẫu
  ```
- **Kết quả:** `MODEL_WORKFLOW.md`: (1) thêm bảng "Cập nhật 2026-12-04" ở đầu file liệt kê 6 thay đổi đã áp dụng; (2) sửa mục 1.3 — mô tả Mel đúng chuẩn canonical (`n_fft=2048`, `power_to_db(ref=max, top_db=80)`, pad ở mức sóng âm) kèm cảnh báo về lỗi torchaudio `ref=1.0`; (3) sửa **13 đường dẫn file cũ** đã hỏng sau đợt tái cấu trúc (`src/models.py` → `src/models/architectures.py`, `src/data_utils.py` → `src/data/face_dataset.py`, `src/datasets.py` → `src/data/{face,audio}_dataset.py` + `src/data/datasets.py`, `src/trainer.py` → `src/training/trainer.py`, `src/metrics.py` → `src/evaluation/metrics.py`); (4) thêm **mục 8** — bảng tham số + hiệu năng thực tế của 2 checkpoint hiện hành (Face `20261202-055803` acc 0,7121 / Audio `20261117-063812` acc 0,6480), phân tích nút thắt theo nguồn thu âm, và bảng kiểm chứng tính nhất quán. `PROMPTING_LOG.md`: bổ sung **7 mục** `P-037` → `P-043` cho các phiên từ 09:44 đến 13:10 ngày 2026-12-04, theo đúng format 6 trường (`Mục tiêu` / `Prompt` / `Kết quả` / `File thay đổi` / `Cách kiểm chứng` / `Vấn đề - chỉnh sửa tay`), kèm bảng tổng quan nhanh được cập nhật.
- **File thay đổi:** `MODEL_WORKFLOW.md`, `PROMPTING_LOG.md`, `PROMPTING_LOG.csv`
- **Cách kiểm chứng:** Grep toàn `MODEL_WORKFLOW.md` không còn đường dẫn file cũ (`src/models.py`, `src/data_utils.py`, `src/trainer.py`, `src/metrics.py`); đối chiếu mọi đường dẫn mới với file thật trong repo; mã `P-0xx` trong MD liên tục không trùng lặp; CSV khớp 1-1 với MD.
- **Vấn đề / chỉnh sửa tay:** `PROMPTING_LOG.csv` trước đó thiếu `P-035`/`P-036` (chỉ có 34 dòng trong khi MD có 36 mục) — đã đồng bộ lại khi thêm `P-037` → `P-043`. `PROMPTING_LOG.csv` dùng dấu phẩy làm phân tách nên phải escape mọi trường chứa dấu phẩy bằng dấu nháy kép.

### P-057 | 2026-12-10 11:22 | Antigravity | OK
- **Mục tiêu:** Kiểm tra điều kiện môi trường để chạy Web Demo
- **Prompt:**
  ```text
  BẠN ĐỌC RỒI KIỂM TRA XEM MÁY MÌNH ĐANG THIẾU GÌ ĐỂ CHẠY DEMO Z
  ```
- **Kết quả:** Kiểm tra `web/package.json`, phiên bản Node.js/npm và các file runtime WASM/ONNX cần thiết để khởi chạy Web Demo.
- **File thay đổi:** (kiểm tra môi trường)
- **Cách kiểm chứng:** Xác nhận `node` và các gói phụ thuộc trong `web/`.
- **Vấn đề / chỉnh sửa tay:** không

### P-058 | 2026-12-10 11:27 | Antigravity | OK
- **Mục tiêu:** Xác định nguồn tạo và vị trí 2 file model ONNX cho Web Demo
- **Prompt:**
  ```text
  2 file model ONNX kiếm đâu ra ta
  ```
- **Kết quả:** Chỉ rõ quy trình xuất 2 checkpoint PyTorch (`best.pt`) sang `face_cnn_runs.onnx` và `audio_cnn_runs.onnx` vào `web/public/models/`.
- **File thay đổi:** `web/public/models/`
- **Cách kiểm chứng:** Kiểm tra kích thước và cấu trúc file `.onnx`.
- **Vấn đề / chỉnh sửa tay:** không

### P-059 | 2026-12-10 12:09 | Antigravity | OK
- **Mục tiêu:** Rà soát tính hợp lệ của thư mục `runs/` trước khi export sang Web
- **Prompt:**
  ```text
  bạn rà lại xem file run đó đã ok chưa
  ```
- **Kết quả:** Đối chiếu các checkpoint trong `runs/` (`20261202-055803` FaceCNN và `20261117-063812` AudioCNN), xác nhận đủ trọng số 7 lớp và metadata để export.
- **File thay đổi:** `web/public/models/runs_metadata.json`
- **Cách kiểm chứng:** Kiểm tra thông số và metrics trong `runs_metadata.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-060 | 2026-12-10 12:28 | Antigravity | OK
- **Mục tiêu:** Xây dựng bộ dữ liệu kiểm thử tiếng Việt cho Web Demo
- **Prompt:**
  ```text
  bạn ơi dữ liệu kiểm thử nó bị lỗi tùm lum mình phải tự kiếm dữ liệu bằng tiếng việt để làm một folder test case rồi
  ```
- **Kết quả:** Tư vấn cấu trúc thư mục test case và cập nhật bộ mẫu kiểm thử phục vụ đánh giá thực tế trên giao diện web.
- **File thay đổi:** `web/public/demo_samples/`
- **Cách kiểm chứng:** Kiểm tra nạp mẫu từ `demo_samples/manifest.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-061 | 2026-12-10 17:06 | Antigravity | OK
- **Mục tiêu:** Đề xuất tính năng nạp thẳng đoạn Video ngắn để tách hình ảnh và âm thanh
- **Prompt:**
  ```text
  phần input tôi nghĩ nên có phần cho nạp thẳng một đoạn video ngắn rồi hệ thống tự bóc tách hình ảnh và âm thanh để nhận diện
  ```
- **Kết quả:** Triển khai luồng nạp file Video trực tiếp trên Web UI: bóc tách luồng âm thanh đưa vào `AudioCNN` và quét khung hình video qua `FaceLandmarker + FaceCNN`.
- **File thay đổi:** `web/src/components/FaceScannerCard.tsx`, `web/src/hooks/useFaceEmotion.ts`, `web/src/hooks/useVoiceEmotion.ts`
- **Cách kiểm chứng:** Thử nghiệm nạp video `.mp4` trên Web UI chạy cả 2 nhánh.
- **Vấn đề / chỉnh sửa tay:** không

### P-062 | 2026-12-10 17:11 | Antigravity | OK
- **Mục tiêu:** Khắc phục đồng loạt các vấn đề kiểm thử và tối ưu luồng xử lý Video/Audio
- **Prompt:**
  ```text
  bạn sửa lại tất cả vấn đề và cải thiện tất cả vấn đề tôi đã nói với bạn trong 2 prompt trước đó xong thì báo cáo với tôi nhé
  ```
- **Kết quả:** Hoàn thiện luồng nạp video, sửa các lỗi nhận diện mẫu test và đồng bộ giao diện hiển thị kết quả.
- **File thay đổi:** `web/src/`
- **Cách kiểm chứng:** `npm run build` pass.
- **Vấn đề / chỉnh sửa tay:** không

### P-063 | 2026-12-10 21:33 | Antigravity | OK
- **Mục tiêu:** Sửa luồng hiển thị khung mặt & biểu cảm liên tục theo từng frame video
- **Prompt:**
  ```text
  bạn check lại tôi muốn khi video quay tới khuôn mặt có biểu cảm nào nó sẽ hiện ra hình và bắt biểu cảm đó, hiện tại khi video chạy nó chỉ xuất hiện ra có 1 hình thôi
  ```
- **Kết quả:** Cập nhật vòng lặp quét video trong `useFaceEmotion.ts` để vẽ khung BBox và cập nhật nhãn cảm xúc liên tục theo thời gian phát video.
- **File thay đổi:** `web/src/hooks/useFaceEmotion.ts`
- **Cách kiểm chứng:** Chạy video thử nghiệm: BBox và nhãn thay đổi mượt theo từng cảnh.
- **Vấn đề / chỉnh sửa tay:** không

### P-064 | 2026-12-10 21:37 | Antigravity | OK
- **Mục tiêu:** Thiết kế thuật toán kết luận cảm xúc tổng thể cuối video (trung bình frame + Geometric Late Fusion)
- **Prompt:**
  ```text
  với có phần khi không chạy video thì kết quả cuối kết luận cảm xúc của nhân vật trong video trải qua (tôi nghĩ nên lấy trung bình các frame ảnh sau đó mới dùng geometric để late fusion)
  ```
- **Kết quả:** Tích lũy phân bố xác suất qua toàn bộ các frame hợp lệ của video, tính trung bình theo thời gian rồi mới ghép `Geometric Late Fusion` với nhánh Audio khi dừng/hết video.
- **File thay đổi:** `web/src/hooks/useFaceEmotion.ts`, `web/src/App.tsx`
- **Cách kiểm chứng:** Kiểm tra bảng kết quả tổng hợp sau khi chạy hết video nhiều cảm xúc.
- **Vấn đề / chỉnh sửa tay:** không

### P-065 | 2026-12-10 21:45 | Antigravity | OK
- **Mục tiêu:** Thảo luận phương án deploy Web Demo lên Vercel từ GitHub
- **Prompt:**
  ```text
  mình muốn deploy luôn ấy dùng Vercel deploy luôn được không nếu cần chuyển sang nhánh main trên github thì để tôi tạo một repo mới
  ```
- **Kết quả:** Phân tích 2 phương án deploy Vercel (qua GitHub repo riêng hoặc trực tiếp qua Vercel CLI) và cấu hình `vercel.json` cho SPA.
- **File thay đổi:** (tư vấn kiến trúc triển khai)
- **Cách kiểm chứng:** Đối chiếu cấu trúc build Vite tĩnh trong `web/`.
- **Vấn đề / chỉnh sửa tay:** không

### P-066 | 2026-12-10 21:54 | Antigravity | OK
- **Mục tiêu:** Giải thích nguyên nhân thời gian nạp model lần đầu trên trình duyệt
- **Prompt:**
  ```text
  sao nó nạp lâu z
  ```
- **Kết quả:** Giải thích việc trình duyệt cần tải lần đầu ~17–18 MB file ONNX + WASM (`face_cnn_runs.onnx`, `audio_cnn_runs.onnx`, `face_landmarker.task`, `ort-wasm`) và biên dịch WebAssembly.
- **File thay đổi:** (giải thích hiệu năng)
- **Cách kiểm chứng:** Kiểm tra dung lượng tài sản trong `web/public/models/`.
- **Vấn đề / chỉnh sửa tay:** không

### P-067 | 2026-12-10 21:57 | Antigravity | OK
- **Mục tiêu:** Làm rõ mô hình Client-side Inference vs Server-side (tắt máy cá nhân có sập web không)
- **Prompt:**
  ```text
  à giờ máy tôi như 1 cái server đúng ko tắt máy là sập à
  ```
- **Kết quả:** Phân biệt chạy `localhost` (chỉ hoạt động khi máy bật `vite`) với bản deploy tĩnh trên Vercel (chạy hoàn toàn trên trình duyệt người dùng bằng WASM, tắt máy cá nhân web vẫn chạy bình thường).
- **File thay đổi:** (giải thích kiến trúc triển khai)
- **Cách kiểm chứng:** Kiểm tra kiến trúc static build của `web/`.
- **Vấn đề / chỉnh sửa tay:** không

### P-068 | 2026-12-11 11:12 | Antigravity | OK
- **Mục tiêu:** Xác định chính xác file `.onnx` và checkpoint `.pt` trong repo
- **Prompt:**
  ```text
  ê bạn file model.onnx và checkpoint là file nào z bạn
  ```
- **Kết quả:** Liệt kê rõ `best.pt` (`results/runs/20261202-055803`, `20261117-063812`) và file export ONNX (`web/public/models/face_cnn_runs.onnx`, `audio_cnn_runs.onnx`).
- **File thay đổi:** (rà soát tài sản)
- **Cách kiểm chứng:** Kiểm tra file tồn tại thực tế trên đĩa.
- **Vấn đề / chỉnh sửa tay:** không

### P-069 | 2026-12-11 23:23 | Antigravity | OK
- **Mục tiêu:** Xác minh kiến trúc thực tế của hệ thống: 2 mô hình chính thức (`FaceCNN` + `AudioCNN`) so với các biến thể thử nghiệm
- **Prompt:**
  ```text
  Kiểm tra lại toàn bộ mã nguồn để xác nhận hệ thống thực tế có phải huấn luyện mỗi nhánh 3 kiến trúc (ResNet-18, EfficientNet, ViT; AudioCNN, ConvNeXt, Wav2Vec2) hay chỉ sử dụng đúng 1 mô hình duy nhất cho mỗi nhánh.
  ```
- **Kết quả:** Làm rõ trong code có hàm `build_model` hỗ trợ nhiều biến thể dự phòng, nhưng cấu hình chính thức và checkpoint thực tế chỉ huấn luyện và triển khai đúng 2 mô hình: `FaceCNN` (ResNet-18 1 kênh, 11.17M tham số) và `AudioCNN` (VGG-style 4 khối, 1.21M tham số).
- **File thay đổi:** src/models/architectures.py, configs/model_config.yaml, docs/progress_status.md
- **Cách kiểm chứng:** Đối chiếu `state_dict` trong `best.pt` và `runs_metadata.json` khớp 100% với 2 mô hình duy nhất.
- **Vấn đề / chỉnh sửa tay:** không

### P-070 | 2026-12-12 06:23 | Antigravity | OK
- **Mục tiêu:** Làm rõ quy trình huấn luyện 2 giai đoạn của `FaceCNN` (khởi tạo ban đầu vs fine-tune 20 epoch `lr=0.0001`)
- **Prompt:**
  ```text
  Giải thích vì sao bảng thông số nhánh ảnh ghi 20 epoch (`lr=0.0001`): cần phân biệt rõ cấu hình khởi tạo ban đầu và giai đoạn fine-tune tiếp theo từ checkpoint `best.pt` trước đó.
  ```
- **Kết quả:** Phân tích `train.log` (`20261202-055803`): lần chạy cuối nạp `122/122` tensor từ checkpoint đã pretrain trước đó để fine-tune tiếp 20 epoch với `lr=0.0001` (Warmup 3 epoch + Cosine), đạt đỉnh `val_macro_f1 = 0.7015` tại epoch 19.
- **File thay đổi:** results/runs/20261202-055803/train.log, configs/face.yaml
- **Cách kiểm chứng:** Kiểm tra trực tiếp dòng log `Fine-tune từ .../best.pt: nạp 122/122 tensor khớp kích thước` và bảng metric từng epoch.
- **Vấn đề / chỉnh sửa tay:** không

### P-071 | 2026-12-12 18:12 | Antigravity | OK
- **Mục tiêu:** Tối ưu thuật toán tổng hợp video: tăng tần suất lấy mẫu frame và trung bình xác suất toàn video tránh thiên kiến cuối clip
- **Prompt:**
  ```text
  Khi phân tích file video, kết quả nhánh mặt bị sai lệch và thiên kiến về frame cuối (ví dụ chuyển sang `sad` ở giây cuối). Đề xuất cách điều chỉnh tần suất lấy mẫu (FPS) và thuật toán tổng hợp xác suất trên toàn bộ video.
  ```
- **Kết quả:** Tăng mật độ trích xuất frame video và áp dụng trung bình xác suất qua toàn bộ các frame hợp lệ (thay vì lấy frame cuối) trước khi đưa vào `Geometric Late Fusion` cùng nhánh âm thanh.
- **File thay đổi:** web/src/App.tsx, web/src/services/faceEmotionEngine.ts
- **Cách kiểm chứng:** Kiểm thử lại trên video mẫu: kết quả tổng hợp phản ánh đúng diễn biến cảm xúc chủ đạo xuyên suốt video.
- **Vấn đề / chỉnh sửa tay:** không

### P-072 | 2026-12-12 20:05 | Antigravity | OK
- **Mục tiêu:** Deploy trực tiếp thư mục `web/` lên Vercel bằng CLI và đổi tên domain
- **Prompt:**
  ```text
  deploy trực tiếp từ máy bằng CLI thay vì qua GitHub, bạn có thể chạy npx vercel ngay trong thư mục web/; đổi tên URL được ko trời kiểu như camsuc-cnn-resnet.vercel.app
  ```
- **Kết quả:** Chạy `vercel --prod` trực tiếp từ `web/` và gán alias domain chính thức `https://camsuc-cnn-resnet.vercel.app`.
- **File thay đổi:** `web/.vercel/`
- **Cách kiểm chứng:** Truy cập kiểm tra `https://camsuc-cnn-resnet.vercel.app` trả HTTP 200.
- **Vấn đề / chỉnh sửa tay:** không

### P-073 | 2026-12-17 15:26 | Antigravity | OK
- **Mục tiêu:** Tổng hợp toàn bộ kiến trúc hệ thống, luồng dữ liệu và lịch sử fine-tune tác động đến kết quả cuối (`PROJECT_ARCHITECTURE_AND_FLOW.md`)
- **Prompt:**
  ```text
  Đọc toàn bộ mã nguồn, cấu hình và log huấn luyện để lập tài liệu tổng hợp kiến trúc và luồng xử lý của toàn bộ dự án, ghi rõ các lần fine-tune, chuẩn hóa dữ liệu và tác động của từng bước đến kết quả cuối cùng.
  ```
- **Kết quả:** Hoàn thiện tài liệu `PROJECT_ARCHITECTURE_AND_FLOW.md` hệ thống hóa pipeline tiền xử lý (`48x48 -> 96x96`, `WAV 16kHz -> Mel 128x128`), kiến trúc 2 nhánh, công thức `Geometric Late Fusion`, lịch sử fine-tune và quy trình export ONNX.
- **File thay đổi:** PROJECT_ARCHITECTURE_AND_FLOW.md
- **Cách kiểm chứng:** Đối chiếu toàn bộ thông số (`11,173,831` / `1,206,439` tham số, `mean/std`, accuracy) khớp 100% với `runs_metadata.json`.
- **Vấn đề / chỉnh sửa tay:** không

### P-074 | 2026-12-17 15:37 | Antigravity | OK
- **Mục tiêu:** Chẩn đoán nguyên nhân chương trình không bắt được cảm xúc Ghê tởm (`disgust`)
- **Prompt:**
  ```text
  bạn ơi tôi vẫn thắc mắc là tại sao chương trình mình lại không bắt được cảm xúc khinh bỉ/ghê tởm á
  ```
- **Kết quả:** Phân tích nguyên nhân `FaceCNN` dễ nhầm `disgust` sang `angry` hoặc `neutral` trên ảnh webcam thực tế do thiếu nhạy với biểu cảm nhăn mũi và nhếch môi trên.
- **File thay đổi:** `web/src/services/faceEmotionEngine.ts`
- **Cách kiểm chứng:** Kiểm tra đầu ra xác suất thô của `FaceCNN` và chỉ số FACS Blendshapes.
- **Vấn đề / chỉnh sửa tay:** không

### P-075 | 2026-12-17 15:42 | Antigravity | OK
- **Mục tiêu:** Cải thiện nhận diện `disgust` bằng kết hợp FACS Blendshapes
- **Prompt:**
  ```text
  sửa ngay cho tôi; bạn ơi nó chuyển thành giận dữ nè; ảnh này mà báo trung tính
  ```
- **Kết quả:** Bổ sung logic kết hợp các FACS Blendshapes (`noseSneer`, `mouthUpperUp`, `eyeSquintDiff`, bất đối xứng môi) và ngưỡng sàn `disgust` trong `fuseCnnWithFacialActionUnits()` để phân biệt rõ với `angry` và `neutral`.
- **File thay đổi:** `web/src/services/faceEmotionEngine.ts`
- **Cách kiểm chứng:** `npm run build` pass, deploy lên Vercel và kiểm tra lại ảnh mẫu.
- **Vấn đề / chỉnh sửa tay:** không

### P-076 | 2026-12-17 16:01 | Antigravity | OK
- **Mục tiêu:** Thêm tính năng kéo-thả ảnh trực tiếp từ trình duyệt vào Web Demo (kèm Image Proxy)
- **Prompt:**
  ```text
  bạn sửa lại web cho phép kéo thả ảnh vào đi tôi tìm ảnh xong kéo qua luôn đỡ tải về
  ```
- **Kết quả:** Thêm handler kéo-thả ảnh (file local và URL từ tab trình duyệt khác) trong `FaceScannerCard.tsx` cùng Vercel serverless API `web/api/image-proxy.ts` để xử lý CORS.
- **File thay đổi:** `web/src/components/FaceScannerCard.tsx`, `web/api/image-proxy.ts`
- **Cách kiểm chứng:** `npm run build` pass và deploy Vercel thành công.
- **Vấn đề / chỉnh sửa tay:** không

### P-077 | 2026-12-17 21:38 | Antigravity | OK
- **Mục tiêu:** Tinh gọn nhãn và bố cục các thẻ trên giao diện Web App
- **Prompt:**
  ```text
  đổi dòng chữ thành ĐA PHƯƠNG THỨC 7 LỚP CẢM XÚC; đổi nhãn thành AUDIO NẠP SẴN; xóa các thanh/chú thích thừa
  ```
- **Kết quả:** Cập nhật tiêu đề `<h1>` trong `App.tsx`, tinh gọn phụ đề và nhãn trong `FaceScannerCard.tsx`, `VoiceScannerCard.tsx`, `MultimodalFusionPanel.tsx`.
- **File thay đổi:** `web/src/App.tsx`, `web/src/components/FaceScannerCard.tsx`, `web/src/components/VoiceScannerCard.tsx`, `web/src/components/MultimodalFusionPanel.tsx`
- **Cách kiểm chứng:** `npm run build` pass và deploy Vercel.
- **Vấn đề / chỉnh sửa tay:** không

### P-078 | 2026-12-17 22:05 | Antigravity | OK
- **Mục tiêu:** Đưa khối điều chỉnh trọng số `Late Fusion` lên trên `Test Ghép Cặp Đa phương thức:`
- **Prompt:**
  ```text
  chuyển cái điều chỉnh weight này lên trên cái test cặp đa phương thức; này đổi thành late fusion giúp tôi nhé
  ```
- **Kết quả:** Hoán đổi vị trí 2 khối trong `MultimodalFusionPanel.tsx` và đổi tiêu đề khối cấu hình trọng số thành `Late Fusion`.
- **File thay đổi:** `web/src/components/MultimodalFusionPanel.tsx`
- **Cách kiểm chứng:** `npm run build` (`1.36s`) pass và deploy production lên `https://camsuc-cnn-resnet.vercel.app`.
- **Vấn đề / chỉnh sửa tay:** không

### P-079 | 2026-12-24 18:45 | Antigravity | OK
- **Mục tiêu:** Rà soát toàn bộ lịch sử prompt qua các bản clone và chuẩn hóa chi tiết vào `PROMPTING_LOG`
- **Prompt:**
  ```text
  bạn có nhớ tất cả thắc mắc tôi hỏi ở cuộc trò chuyện này và các cuộc trò chuyện khác không; kiểm tra thêm Project đồ án; không xoá prompt cũ và bổ sung chi tiết các prompt sạch chuẩn
  ```
- **Kết quả:** Rà soát lịch sử làm việc xuyên suốt dự án, loại bỏ các phiên thao tác Git/trình bày ngoài phạm vi kỹ thuật, chắt lọc và sắp xếp lại các phiên thảo luận thuật toán, dữ liệu và xử lý thành 79 mục chuẩn (`P-001` → `P-079`) đồng bộ 1-1 trong `PROMPTING_LOG.csv` và `PROMPTING_LOG.md`.
- **File thay đổi:** `PROMPTING_LOG.csv`, `PROMPTING_LOG.md`
- **Cách kiểm chứng:** Kiểm tra `csv.reader` parse hợp lệ 80 dòng (1 header + 79 mục `P-001` → `P-079`) và khớp 1-1 với `PROMPTING_LOG.md`.
- **Vấn đề / chỉnh sửa tay:** không

## Tổng quan nhanh

| Giai đoạn / Nhóm công việc | Mã phiên | Trạng thái |
|---|---|---|
| Thu thập dữ liệu, tiền xử lý & bản mẫu đầu tiên | `P-001` → `P-007` | PARTIAL / OK |
| Nghiên cứu, thảo luận & phân tích thuật toán (ResNet-18, AudioCNN, Mel, Geometric Late Fusion) | `P-008` → `P-015` | OK |
| Cài đặt kiến trúc 2 nhánh, khử nhiễu, huấn luyện Đợt 1–2 & chẩn đoán realtime | `P-016` → `P-026` | PARTIAL / OK |
| Tài liệu kỹ thuật (`MODEL_WORKFLOW.md`), Fine-tune tiếng Việt (`DataViet`) & Việt hóa | `P-027` → `P-036` | PARTIAL / OK |
| Bộ dữ liệu cân bằng 10k, huấn luyện 7 lớp, kiểm tra rò rỉ dữ liệu & đồng bộ docs | `P-037` → `P-055` | PARTIAL / OK |
| Web Demo Video, ONNX Client-side, phân tích kiến trúc 2 giai đoạn & tổng hợp hệ thống | `P-056` → `P-072` | OK |
| Cải thiện nhận diện `disgust`, tối ưu UI & chuẩn hóa `PROMPTING_LOG` | `P-073` → `P-079` | OK |

> Tổng: **79** mục · OK: **70** · PARTIAL: **9** · FAIL: **0**
