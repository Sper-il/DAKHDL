# Ghi chú nguyên nhân: kết quả thấp của checkpoint cũ do bộ `data/processed` bị tráo nhãn

## Lưu ý cốt lõi

Các con số như `disgust` trên tập test chỉ đúng **2,9%**, `fear` **18,6%**, `angry` **20,7%**, trong khi trên validation đạt lần lượt **36,7% / 55,7% / 69,7%**, **không thể được dùng làm bằng chứng định lượng thuần túy cho lệch miền FER+ → RAF-DB**.

Lý do: checkpoint được đánh giá là `results/training/20270101-015602`, được huấn luyện lúc khoảng **10:49 sáng 01/01/2027**, tức là **trước** lúc sửa ánh xạ nhãn FER+ trong `extract_raw.py` (13:28) và trích xuất lại dữ liệu thô (13:31). Nói cách khác, mô hình cũ học từ bộ `data/processed` mà ba lớp `neutral`, `sad` và `surprise` đã bị tráo vòng tròn ngay từ đầu. Mọi kết quả của checkpoint này — cả ở validation, cả ở test, và cả ở bốn lớp tưởng như không bị tráo trực tiếp — đều là kết quả của một mô hình được giám sát bằng nhãn sai.

Vì vậy, khi viết báo cáo **không được** diễn giải đơn giản rằng:

> “Mô hình giảm mạnh trên test vì lệch miền từ ảnh xám 48×48 sang ảnh màu RAF-DB.”

Câu đúng hơn là:

> “Checkpoint cũ được huấn luyện trên dữ liệu đã bị tráo nhãn ở ba lớp `neutral`/`sad`/`surprise`; do đó khoảng cách validation–test quan sát được từ checkpoint này bị nhiễm bởi lỗi nhãn, và chưa đủ cơ sở để tách định lượng phần lỗi do lệch miền. Cần huấn luyện lại trên dữ liệu đã sửa nhãn rồi mới đánh giá lại các nguyên nhân còn lại.”

## 1. Dòng thời gian cần ghi rõ trong báo cáo

| Thời điểm | Sự kiện | Ý nghĩa |
|---|---|---|
| Trước khi sửa | `extract_raw.py` dùng `FERPLUS_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]` | Sai thứ tự so với metadata `ClassLabel` gốc của FER+: `0 anger, 1 disgust, 2 fear, 3 happiness, 4 neutral, 5 sadness, 6 surprise`. |
| Hệ quả trực tiếp | Ảnh `neutral` thật bị đưa vào thư mục `sad`; ảnh `sadness` thật bị đưa vào `surprise`; ảnh `surprise` thật bị đưa vào `neutral` | Toàn bộ chuỗi về sau — EDA cũ, manifest chia tập cũ, `data/processed` cũ và quá trình huấn luyện cũ — đều kế thừa nhãn sai này. |
| 01/01/2027 khoảng 10:49–12:02 | Chạy huấn luyện tạo ra `results/training/20270101-015602` | Checkpoint này học nhãn sai. Chỉ số `best_val_accuracy = 0,6914` cũ là accuracy trên validation bị tráo nhãn giống hệt train, nên chỉ chứng minh mô hình học được quy ước nhãn sai nhất quán, không chứng minh năng lực cảm xúc thật. |
| 01/01/2027 13:28–13:31 | Sửa `FERPLUS_LABELS`, trích xuất lại `face_train`, ghi lại `metadata.csv` và `SOURCES.md` | Dữ liệu thô trên đĩa trở nên đúng; đã đối chiếu toàn bộ 33.662 file với nhãn gốc trong parquet, không còn trường hợp lệch. |
| Sau đó | Chạy lại EDA, chia tập, xử lý lại `data/processed` và xác minh truy vết | Chuỗi dữ liệu mới sạch nhãn. Tuy nhiên điều này **không tự động sửa checkpoint cũ**. |
| Khi đánh giá lại gần đây | Nạp checkpoint cũ lên validation/test mới đã sửa nhãn | Nhằm chẩn đoán mức độ nhiễm nhãn, không phải kết quả chính thức của mô hình mới. |

## 2. Vì sao các lớp không bị tráo trực tiếp vẫn có kết quả rất thấp trên test?

Bốn lớp `angry`, `disgust`, `fear` và `happy` không bị đổi tên trực tiếp trong ánh xạ FER+. Tuy vậy, không thể suy ra rằng kết quả test thấp của chúng là “lỗi thật không liên quan đến tráo nhãn”, vì mô hình học jointly trong một bài toán phân loại duy nhất:

1. **Nhãn sai làm nhiễm biểu diễn đặc trưng.** Ba lớp bị tráo chiếm phần lớn dữ liệu FER+ (đặc biệt `neutral` thật có 12.992 ảnh trong parquet gốc). Backbone và đầu phân loại phải tối ưu cho các ranh giới cảm xúc sai, kéo theo đặc trưng dùng chung cho cả bốn lớp còn lại.
2. **Ranh giới quyết định bị kéo lệch.** Khi `neutral` bị dạy thành `sad`, `sadness` thành `surprise` và `surprise` thành `neutral`, các vùng đặc trưng trung tính, buồn và ngạc nhiên bị gán sai cho nhau. Trong không gian đặc trưng đó, `disgust` và `fear` vốn dễ nhầm với `angry`, `sad`, `surprise` sẽ càng dễ bị đẩy sang các lớp sai lân cận.
3. **Phân bố và nhân bản trong bộ `processed` cũ cũng sai theo thư mục.** Bộ cũ cân bằng theo thư mục đã bị tráo, nên số ảnh gốc, số bản augment và tốc độ lặp lại của từng khái niệm cảm xúc thật bị sai lệch so với ý đồ thiết kế. Ví dụ thư mục `sad` cũ thực chất chứa ảnh `neutral` thật và có nguồn ảnh gốc rất lớn, trong khi thư mục `neutral` cũ thực chất chứa `surprise` thật.
4. **Validation cũ cho cảm giác an toàn giả tạo.** Vì train và validation cùng sai theo một quy ước giống hệt nhau, mô hình có thể đạt accuracy cao mà không cần học đúng khái niệm cảm xúc. Khi chuyển sang test RAF-DB (đúng nhãn), độ lệch này cộng hưởng với khác biệt miền thật, nên không thể tách phần nào do nhãn, phần nào do miền nếu chỉ nhìn checkpoint cũ.

Nói ngắn gọn: **“không bị tráo tên trực tiếp” không đồng nghĩa với “không bị ảnh hưởng bởi tráo nhãn”.**

## 3. Kết quả chẩn đoán sau khi hoán vị ngược dự đoán

Để ước lượng phần lỗi do tên nhãn, tôi đã hoán vị ngược đầu ra của checkpoint cũ theo quy tắc đã biết: đầu ra cũ `sad` đọc lại là `neutral`, `surprise` là `sad`, `neutral` là `surprise`. Đây chỉ là phép chẩn đoán trên checkpoint cũ, **không phải** mô hình đã được sửa:

| Nhánh mặt | Accuracy thô | Macro-F1 thô | Accuracy sau hoán vị ngược | Macro-F1 sau hoán vị ngược |
|---|---:|---:|---:|---:|
| Validation | 0,3938 | 0,4159 | 0,7224 | 0,7096 |
| Test | 0,3988 | 0,2825 | 0,4669 | 0,3508 |

Sau hoán vị ngược, trên validation, ba lớp đã bị tráo đạt `sad` 77,3%, `surprise` 90,0% và `neutral` 82,3%. Điều này chứng minh mô hình cũ đã học được hình ảnh cảm xúc theo quy ước bị đổi tên một cách nhất quán.

Tuy nhiên, trên test các lớp như `disgust` vẫn chỉ 2,9%, `fear` 18,6% và `angry` 20,7%. Các con số này **vẫn không phải bằng chứng sạch cho lệch miền**, vì chính backbone và ranh giới quyết định của mô hình đã được tạo thành dưới sự giám sát sai. Phép hoán vị ngược chỉ sửa tên đầu ra ở tầng cuối, không sửa được biểu diễn đặc trưng đã học sai, cũng không khôi phục được quá trình huấn luyện và cân bằng mẫu đã bị nhiễm.

Vì vậy, phát biểu an toàn là:

> Sau khi sửa tên nhãn ở đầu ra, khoảng cách validation–test vẫn còn lớn; khoảng cách này phản ánh tổng hợp của biểu diễn đã học dưới nhãn sai và khác biệt miền thật. Chưa thể kết luận tỉ lệ đóng góp của từng phần cho tới khi train lại trên dữ liệu đúng.

## 4. Đánh giá lại từng nguyên nhân đã nêu trước đây

### 4.1. Lệch miền FER+ → RAF-DB: vẫn là rủi ro thật, nhưng chưa đo được bằng checkpoint cũ

Các khác biệt sau đây là thuộc tính độc lập của dữ liệu và vẫn đúng trên dữ liệu mới:

- FER+ gồm ảnh xám 48×48; RAF-DB gồm ảnh RGB với 124 kích thước khác nhau.
- Độ nét trung vị của RAF-DB thấp hơn nhiều so với FER+ theo thống kê EDA mới.
- Tỉ lệ phát hiện mặt bằng Haar và diện tích mặt trung vị khác nhau giữa hai tập.

Những điểm này cho thấy lệch miền là một rủi ro có thật và cần kiểm soát khi train lại. Nhưng mức độ nghiêm trọng của nó đối với accuracy **chưa được chứng minh** bởi checkpoint cũ, vì checkpoint đó đồng thời bị nhiễm lỗi nhãn. Không nên ghi rằng chính lệch miền đã gây ra `disgust = 2,9%` khi chưa có mô hình sạch để đối chứng.

### 4.2. Lớp `happy` đạt 72,8% trên test: không nên suy diễn quá mạnh

`happy` không bị tráo tên trực tiếp và đạt cao tương đối trên test của checkpoint cũ. Điều này gợi ý tín hiệu cười có thể bền vững hơn, nhưng vẫn chỉ là quan sát trên mô hình bị nhiễm nhãn. Không nên kết luận dứt khoát rằng “`happy` sống sót vì biểu cảm cười ổn định qua hai miền” cho tới khi mô hình mới cho kết quả tương tự.

### 4.3. Nhân bản augment của lớp hiếm: cần trao đổi thận trọng

Ở bộ `processed` mới, `disgust` có 178 ảnh gốc duy nhất được nhân bản thành 5.000 mẫu (hệ số 28,1 lần) và `fear` có 616 ảnh gốc thành 5.000 mẫu (8,1 lần). Đây là đặc tính của thiết kế cân bằng vật lý và vẫn là rủi ro đáng chú ý.

Tuy nhiên cần phân biệt hai việc:

- Số lượng ảnh gốc duy nhất của `disgust` và `fear` không bị thay đổi bởi lỗi tráo ba lớp kia, vì hai thư mục này vốn đúng.
- Hiệu ứng huấn luyện thật của nhân bản trong checkpoint cũ vẫn bị nhiễm bởi nhãn sai của các lớp còn lại và bởi cách bộ `processed` cũ phân bổ bản sao theo thư mục sai.

Do đó, có thể nêu nhân bản là rủi ro phương pháp luận, nhưng không nên khẳng định nó là nguyên nhân đã chứng minh của `disgust = 2,9%` trong lần đánh giá checkpoint cũ.

### 4.4. Haar crop không nhất quán: cần tính lại theo nhãn đúng và kiểm chứng lại

Tỉ lệ Haar theo từng lớp trích từ index cũ đối với `sad`, `surprise`, `neutral` đã bị gán sai tên lớp, nên không được tái sử dụng nguyên văn làm bằng chứng theo lớp. Sau khi xử lý lại, cần dùng thống kê từ index mới. Về mặt phương pháp, việc chỉ crop khi Haar phát hiện mặt vẫn tạo ra hai chế độ đầu vào là `haar-expanded-20pct` và `full-image`, và đây là rủi ro cần kiểm tra lại bằng ablation trên mô hình sạch.

### 4.5. Nhiễu nhãn FER+ và độ khó tự nhiên: là giả thuyết nền, chưa phải kết luận từ lần chạy này

FER+ có thể chứa nhiễu nhãn do con người gán, và một số cảm xúc khó tách hơn (ví dụ `disgust` với `angry`, `fear` với `surprise`) là điều hợp lí. Nhưng trong checkpoint cũ, ba lớp bị tráo đã làm các cặp nhầm lẫn này càng thêm rối. Vì vậy, không nên dùng confusion matrix cũ để chứng minh mức nhiễu tự nhiên của FER+.

### 4.6. Nhánh audio: không bị nhiễm bởi lỗi nhãn FER+

Nhánh âm thanh dùng RAVDESS và TESS, không dùng ánh xạ FERPLUS_LABELS, nên các phát hiện sau đây không bị vô hiệu bởi lỗi tráo nhãn mặt:

- Lệch miền RAVDESS → TESS về sample rate, thời lượng, khoảng lặng, nhiễu nền và người nói.
- Train chỉ gồm hai câu nói cố định, nên validation tách theo người nói vẫn chưa đo được khái quát theo nội dung lời nói.
- EMA decay 0,995 bị trễ theo số bước trên tập audio nhỏ.

Tuy nhiên, ngay cả với audio, cần tránh nói quá mức nhân quả khi chưa ablation. Đây là các yếu tố rủi ro có chứng cứ dữ liệu độc lập, không phải hệ quả của lỗi FER+.

## 5. Kết luận đã hiệu chỉnh

1. **Nguyên nhân đã xác định chắc chắn:** bộ `data/processed` cũ bị tráo vòng tròn `neutral` → `sad` → `surprise` → `neutral` do ánh xạ sai trong `extract_raw.py`. Đây là nguyên nhân gốc của kết quả thảm hại ở ba lớp này và của chỉ số validation cũ gây hiểu lầm.
2. **Checkpoint cũ không còn giá trị làm bằng chứng cho độ lớn của lệch miền.** Sau khi hoán vị ngược tên đầu ra, khoảng cách validation–test vẫn còn, nhưng mô hình đó đã học dưới sự giám sát sai, nên phần còn lại là tổng hợp không tách được giữa biểu diễn bị nhiễm nhãn và khác biệt miền thật.
3. **Các lớp `angry`, `disgust`, `fear`, `happy` vẫn bị ảnh hưởng gián tiếp** vì cùng được huấn luyện jointly với dữ liệu bị tráo nhãn. Vì vậy, không được trình bày các giá trị 2,9%, 18,6% hay 20,7% trên test như “lỗi thật thuần túy do domain shift”.
4. **Lệch miền, nhân bản lớp hiếm, Haar crop không nhất quán và nhiễu nhãn FER+ vẫn là các rủi ro cần kiểm tra lại**, nhưng trạng thái đúng hiện nay là “giả thuyết/nguy cơ có cơ sở dữ liệu”, chưa phải “nguyên nhân đã chứng minh bằng thực nghiệm sạch”.
5. **Nhánh audio phải tách riêng khi biện luận.** Lỗi FER+ không áp dụng cho audio; các vấn đề domain shift, nội dung hai câu nói và EMA cần được đánh giá bằng checkpoint audio và các ablation riêng.

## 6. Việc phải làm để xác định nguyên nhân thật

Để khôi phục khả năng suy luận nhân quả, cần thực hiện tối thiểu các bước sau:

1. Huấn luyện lại nhánh mặt trên `data/processed` mới đã sửa nhãn, giữ nguyên cấu hình càng nhiều càng tốt so với lần cũ.
2. Đánh giá lại validation và test bằng checkpoint mới; chỉ khi đó mới kết luận `disgust`, `fear`, `angry` có thật sự thấp vì lệch miền hay không.
3. So sánh checkpoint mới với checkpoint cũ sau hoán vị ngược để định lượng phần cải thiện do sửa nhãn.
4. Nếu trên mô hình sạch vẫn còn khoảng cách validation–test lớn, mới tiến hành ablation theo thứ tự: thống nhất crop, hạn chế nhân bản lớp hiếm kèm class weight theo số ảnh gốc, augmentation mô phỏng miền (làm mờ, giảm độ phân giải, chuyển xám, thay đổi sáng), rồi mới kết luận về nhiễu nhãn FER+.
5. Nén lại thư mục `data` đã sửa thành `data.7z` và thay file trên Google Drive trước khi chạy Colab, nếu không notebook sẽ tiếp tục tải dữ liệu cũ bị tráo nhãn.

## 7. Câu lưu ý khuyến nghị dùng trong báo cáo

> **Lưu ý về checkpoint cũ:** Các kết quả confusion matrix thu được từ checkpoint `20270101-015602` không được dùng làm kết quả chính thức vì checkpoint này được huấn luyện trước khi sửa lỗi ánh xạ nhãn FER+; tại thời điểm huấn luyện, ba lớp `neutral`, `sad` và `surprise` trong bộ `data/processed` đã bị tráo vòng tròn. Do đó, đặc biệt khoảng cách giữa validation và test của checkpoint cũ vừa phản ánh lỗi nhãn vừa có thể chứa ảnh hưởng của lệch miền. Các nguyên nhân còn lại (lệch miền, mất cân bằng lớp hiếm, crop không nhất quán) chỉ được khẳng định sau khi huấn luyện lại trên dữ liệu đã sửa nhãn và thực hiện đánh giá đối chứng.
