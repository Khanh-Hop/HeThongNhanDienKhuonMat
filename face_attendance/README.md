# Nhận diện khuôn mặt phục vụ điểm danh tự động — Pipeline Xử lý ảnh tự cài đặt

**Môn học:** Xử lý ảnh và Thị giác máy tính
**Đề tài:** Xây dựng và đánh giá pipeline nhận diện khuôn mặt phục vụ điểm danh tự động bằng dữ liệu tự thu thập kết hợp dataset công khai, sử dụng tiền xử lý ảnh, đặc trưng **LBP/HOG** và bộ phân loại **KNN tự cài đặt**.

Dự án gồm **hai lớp**:
- **Lớp thí nghiệm xử lý ảnh** (`src/`, `run_*.py`, `notebooks/`) — phần chính để chấm môn: toàn bộ thuật toán (grayscale, histogram equalization, Gaussian, Sobel, LBP, HOG, KNN, metrics) **tự cài bằng NumPy**, không dùng API hộp đen.
- **Lớp ứng dụng web** (`face_attendance/`) — phục vụ **demo** ghi nhận điểm danh trực quan, dùng pipeline tự cài qua `pipeline_adapter.py`.

> [!IMPORTANT]
> **Nguyên tắc cốt lõi:** KHÔNG dùng `cv2.face.LBPHFaceRecognizer`, `cv2.HOGDescriptor`, `skimage.feature.hog/local_binary_pattern`, `sklearn.neighbors/svm/metrics` trong phần lõi thuật toán. OpenCV chỉ dùng để mở webcam và phát hiện khuôn mặt (Haar Cascade) cho việc thu thập/cắt ảnh trong bản demo.

---

## 1. Cấu trúc thư mục dự án

```
face_attendance/                         # Thư mục gốc dự án
├── src/                                 # THUẬT TOÁN TỰ CÀI (phần lõi chấm điểm)
│   ├── preprocessing.py                 #   Grayscale, histogram equalization, resize, normalize
│   ├── filters.py                       #   Gaussian kernel, convolve2d, Sobel
│   ├── lbp.py                           #   LBP image + spatial LBP histogram
│   ├── hog.py                           #   HOG descriptor + visualization
│   ├── knn.py                           #   KNN + unknown rejection theo ngưỡng T
│   ├── metrics.py                       #   Confusion matrix, precision/recall/F1, FAR/FRR
│   ├── dataset.py                       #   Nạp ảnh, tạo split, metadata CSV
│   ├── features.py                      #   Pipeline trích xuất đặc trưng M1..M5
│   └── visualization.py                 #   Ảnh trung gian, biểu đồ, confusion matrix
├── tests/
│   └── test_algorithms.py               # Unit test kiểm tra tính đúng đắn của thuật toán tự cài
├── notebooks/                           # Jupyter Notebooks thuyết trình/chấm độc lập
│   ├── 01_data_audit.ipynb              #   Kiểm tra chất lượng và chuẩn hóa dữ liệu
│   ├── 02_baseline_and_features.ipynb   #   Chạy các mô hình baseline M1-M5 & hiện ảnh trung gian
│   ├── 03_parameter_sweep.ipynb         #   Khảo sát chi tiết tham số thuật toán
│   └── 04_unknown_detection.ipynb       #   Thí nghiệm từ chối người lạ (FAR/FRR)
├── face_attendance/                     # ỨNG DỤNG WEB DEMO (Flask + MySQL)
│   ├── app.py                           #   Flask Web Server - Xử lý API và giao diện web
│   ├── config.py                        #   Cấu hình kết nối MySQL, camera và tham số
│   ├── database.py                      #   Kết nối và các hàm thao tác CSDL MySQL
│   ├── pipeline_adapter.py              #   Cầu nối giữa Web App và pipeline tự cài (src/)
│   ├── build_model_files.py             #   Trích xuất đặc trưng hàng loạt từ dataset -> thư mục models/
│   ├── recognize_pipeline.py            #   Demo nhận diện offline bằng camera/webcam qua terminal
│   ├── image_processing.py              #   Tiền xử lý ảnh (CLAHE, Bilateral, HSV skin) cho mục Playground
│   ├── create_mock_data.py              #   Tạo tài khoản và lịch sử điểm danh mẫu để demo nhanh
│   ├── export_excel.py                  #   Hỗ trợ xuất báo cáo điểm danh ra file Excel
│   ├── sql/
│   │   └── schema.sql                   #   Script SQL tạo database và bảng dữ liệu
│   ├── templates/                       #   Giao diện HTML (Home, Dashboard, Students, Train, History, Playground...)
│   ├── dataset/                         #   Dữ liệu ảnh khuôn mặt tự chụp đăng ký (7 người known)
│   └── models/                          #   Thư mục lưu mô hình đặc trưng trích xuất tự cài (5 file .npy/.json)
├── dataset/                             # Ảnh người không đăng ký (unknown set) để đo FAR/FRR
├── data/splits/                         # Metadata phân chia tập dữ liệu train/val/test
├── results/                             # Nơi tự động lưu các biểu đồ, ảnh quét tham số và số liệu CSV
├── report/                              # File báo cáo bằng Word/Markdown hoàn chỉnh
└── requirements.txt                     # Danh sách thư viện Python cần cài đặt
```

---

## 2. Cài đặt môi trường

### Khởi tạo và kích hoạt môi trường ảo (khuyến nghị)
```powershell
# Chuyển vào thư mục dự án
cd face_attendance

# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt trên Windows PowerShell:
.venv\Scripts\Activate.ps1

# Hoặc kích hoạt trên macOS/Linux:
source .venv/bin/activate
```

> [!NOTE]
> Trên Windows, nếu PowerShell báo lỗi bảo mật không cho kích hoạt script, bạn có thể cấp quyền bằng lệnh:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process`
> Hoặc chạy trực tiếp mà không cần kích hoạt bằng cách gọi trực tiếp đường dẫn: `.venv\Scripts\python.exe` và `.venv\Scripts\pip.exe`.

### Cài đặt các gói thư viện phụ thuộc
```bash
pip install -r requirements.txt
```
*Lưu ý: Dự án bắt buộc sử dụng `opencv-contrib-python` thay vị bản thường `opencv-python` để hỗ trợ hiển thị luồng video và các tính năng phụ trợ.*

---

## 3. Cấu hình cơ sở dữ liệu (MySQL)

Để chạy được Web App, bạn cần cấu hình cơ sở dữ liệu MySQL cục bộ trên máy:
1. Mở file [face_attendance/config.py](file:///c:/Users/Admin/Documents/NhomA_Hethongnhandienkhuonmat/face_attendance/face_attendance/config.py), sửa cấu hình kết nối tại mục `DB_CONFIG` cho khớp với tài khoản MySQL của bạn (đặc biệt là mật khẩu):
   ```python
   DB_CONFIG = {
       "host": "localhost",
       "user": "root",
       "password": "MAT_KHAU_MYSQL_CUA_BAN", 
       "database": "face_attendance_db",
       "port": 3306
   }
   ```
2. Bạn có thể tự import cấu trúc bảng bằng lệnh:
   ```bash
   mysql -u root -p < face_attendance/sql/schema.sql
   ```
   *Hoặc bỏ qua bước này, hệ thống sẽ tự động khởi tạo CSDL khi bạn chạy file `app.py` lần đầu tiên.*

---

## 4. Chạy thí nghiệm (Phần chính để chấm điểm thuật toán)

Bạn có thể chạy các kịch bản thực nghiệm từ thư mục gốc để đánh giá chất lượng thuật toán tự viết:

```bash
# (0) Kiểm tra tính đúng đắn của thuật toán tự cài qua Unit Test
python tests/test_algorithms.py

# (1) Chạy baseline M1..M5 trên dữ liệu tự chụp -> kết quả lưu ở results/metrics/self_results.csv
python run_experiment.py --data face_attendance/dataset --tag self

# (1b) Chạy thực nghiệm trên dataset công khai ORL/AT&T (nếu có)
python run_experiment.py --data data/public/orl_att --tag public --size 92 112

# (2) Khảo sát tham số (Accuracy/Macro-F1) trên tập Validation
python run_parameter_sweep.py --data face_attendance/dataset

# (2b) Sinh ảnh khảo sát song song trực quan (độ nhiễu Gaussian, ngưỡng Sobel, tham số LBP, HOG)
python run_sweep_images.py --data face_attendance/dataset

# (3) Thí nghiệm từ chối người lạ (vẽ biểu đồ FAR/FRR theo ngưỡng T)
python run_unknown_detection.py --known face_attendance/dataset --unknown dataset
```

Bạn cũng có thể khởi chạy giao diện Jupyter Notebook để chạy và xem trực quan biểu đồ, phân tích kết quả:
```bash
pip install jupyter
jupyter lab
# Mở và chạy các file trong thư mục notebooks/
```

---

## 5. Chạy ứng dụng Web Demo (Flask Web App)

### Bước 1: Trích xuất đặc trưng & xây dựng cơ sở dữ liệu mô hình
Trước khi khởi chạy web lần đầu hoặc khi thêm ảnh sinh viên mới, bạn cần trích xuất đặc trưng để tạo ra 5 file dữ liệu mô hình lưu ở `face_attendance/models/`:
```bash
# Trích xuất đặc trưng hàng loạt từ dataset tự chụp
python face_attendance/build_model_files.py --data face_attendance/dataset --out face_attendance/models
```

### Bước 2: Chạy demo offline bằng giao diện dòng lệnh (CLI)
Nếu muốn chạy nhận diện khuôn mặt qua webcam nhanh từ terminal không cần mở web:
```bash
python face_attendance/recognize_pipeline.py
```

### Bước 3: Khởi động Web App chính
```bash
python face_attendance/app.py
```
Sau đó, truy cập bằng trình duyệt web theo địa chỉ: **`http://localhost:5000`**

### Sử dụng điện thoại làm Camera thay thế Webcam (tùy chọn)
1. Cài đặt ứng dụng **"IP Webcam"** (Android) hoặc **"IP Camera Lite"** (iOS) trên điện thoại.
2. Kết nối điện thoại và máy tính vào **cùng một mạng Wifi**.
3. Mở ứng dụng trên điện thoại, bấm **Start Server** và copy địa chỉ URL hiển thị (ví dụ: `http://192.168.1.5:8080`).
4. Mở file [face_attendance/config.py](file:///c:/Users/Admin/Documents/NhomA_Hethongnhandienkhuonmat/face_attendance/face_attendance/config.py), sửa dòng:
   ```python
   CAMERA_SOURCE = "http://192.168.1.5:8080/video" # Nhớ thêm /video ở cuối
   ```

---

## 6. Tài khoản đăng nhập mặc định & Quy trình sử dụng Web

### Tài khoản mặc định
* **Tài khoản Admin/Giảng viên:** Tên đăng nhập: `admin` | Mật khẩu: `admin123`
* **Tài khoản Sinh viên:** Tên đăng nhập: *Mã số sinh viên* (ví dụ: `SV001`) | Mật khẩu: *Mã số sinh viên* (ví dụ: `SV001`)

> [!TIP]
> **Tạo dữ liệu mẫu nhanh:** Bạn có thể chạy lệnh sau để tự động tạo sẵn 5 tài khoản sinh viên mẫu và lịch sử điểm danh 5 ngày gần nhất vào CSDL:
> `python face_attendance/create_mock_data.py`

### Quy trình sử dụng đầy đủ trên giao diện
```
Đăng nhập Admin ➔ Quản lý sinh viên ➔ Thêm sinh viên mới ➔ Bấm "Chụp ảnh" (thu thập đủ 60 ảnh mẫu)
                                                                    │
Lịch sử & Báo cáo 🗠 🢘 Điểm danh tự động 🢘 Huấn luyện mô hình 🢘 Huấn luyện lại (cập nhật models/)
```

---

## 7. Các Trang chức năng chính trên Web
1. **Trang chủ (`/`):** Giới thiệu hệ thống, mục tiêu nghiên cứu và luồng xử lý ảnh.
2. **Điểm danh thời gian thực (`/admin/dashboard`):** Nhận diện trực tiếp khuôn mặt qua camera, hiển thị ảnh xử lý trung gian thực tế của pipeline (`Gốc` -> `Xám` -> `CLAHE` -> `Bilateral` -> `LBP`).
3. **Quản lý Sinh viên (`/students`):** Thêm/xóa sinh viên, bật camera chụp ảnh khuôn mặt tự động (lấy 60 mẫu ảnh khác nhau).
4. **Huấn luyện mô hình (`/train`):** Bấm nút kích hoạt trích xuất đặc trưng LBP+HOG cục bộ và ghi đè mô hình phân loại.
5. **Lịch sử & Báo cáo (`/history`):** Bộ lọc điểm danh theo ngày/khoảng ngày và xuất báo cáo ra file Excel.
6. **Khảo sát tham số (`/playground`):** Cho phép tải ảnh lên bất kỳ để tự điều chỉnh các tham số lọc nhiễu, cân bằng sáng trực quan.
7. **Dashboard sinh viên (`/student/dashboard`):** Xem lịch sử điểm danh cá nhân, tỷ lệ đi học và tự điểm danh từ xa qua camera thiết bị.

---

## 8. Các Mô hình thực nghiệm (Baseline) so sánh

| Mã | Pipeline xử lý | Vai trò / Ý nghĩa |
|----|----------------|-------------------|
| **M1** | Resize ➔ Gray ➔ Raw Pixel ➔ KNN | Baseline đơn giản nhất |
| **M2** | + Histogram Equalization (HE) | Đánh giá tác động của cân bằng sáng |
| **M3** | Gray ➔ HE ➔ **LBP** histogram ➔ KNN | Đánh giá đặc trưng kết cấu cục bộ |
| **M4** | Gray ➔ Gaussian ➔ Sobel ➔ **HOG** ➔ KNN | Đánh giá đặc trưng hình dạng/biên độ |
| **M5** | HE + Gaussian ➔ **LBP + HOG** ➔ KNN | **Phương pháp đề xuất chính** |
| **M6** | M5 + Ngưỡng từ chối người lạ $T$ | Đánh giá khả năng từ chối người lạ |

### Kết quả thực nghiệm mẫu (Dữ liệu tự chụp, 7 người, Ảnh 100x100, k=3)
| Mã | Accuracy | Macro-F1 | Số chiều Vector |
|----|:-------:|:--------:|:--------:|
| **M1** | 0.845 | 0.849 | 10000 |
| **M2** | 0.833 | 0.843 | 10000 |
| **M3** | 0.821 | 0.819 | 16384 |
| **M4** | 0.714 | 0.671 | 4356 |
| **M5** | 0.738 | 0.729 | 20740 |

> **Nhận xét thực tế:** Do dữ liệu tự chụp thu thập trong môi trường tương đồng, độ biến động về ánh sáng và góc chụp thấp, nên mô hình raw pixel (M1) cho độ chính xác rất cao. Tuy nhiên, sự kết hợp LBP+HOG (M5) thể hiện ưu thế vượt trội ở **Mô hình M6 (Từ chối người lạ)** nhờ tạo khoảng cách phân tách rõ ràng giữa người quen và người lạ so với việc dùng raw pixel.

---

## 9. Đối chiếu yêu cầu Rubric môn học

| Tiêu chí Rubric | Đáp ứng ở đâu trong dự án |
|---|---|
| Phát biểu giả thuyết & tiêu chí đánh giá | `report/bao_cao.md` (§1, §2) & `notebooks/02` |
| Sử dụng ít nhất 3 kỹ thuật xử lý ảnh (2 kỹ thuật thuộc Ch.3/4/5) | Cân bằng sáng HE (Ch.3), Sobel & Gaussian (Ch.3), LBP (Ch.3/5), HOG (Ch.3), KNN (Ch.5). Xem chi tiết tại bảng ánh xạ `bao_cao.md` §3 |
| Dữ liệu thực tế và mô tả nguồn gốc | Ảnh tự chụp của nhóm (`face_attendance/dataset`) kết hợp tập dữ liệu công khai ORL/AT&T |
| Minh họa ảnh trung gian qua các bước | Có sẵn ảnh trong `results/intermediate_images/` và xem trực tiếp trên tab điểm danh web |
| Khảo sát tham số (tối thiểu 3 giá trị + biểu đồ + nhận xét) | `run_parameter_sweep.py` sinh bảng CSV; ảnh trực quan lưu trong `results/parameter_sweep/` |
| Sử dụng chỉ số định lượng đầy đủ | Tự viết các hàm tính Accuracy, Precision, Recall, F1-macro, FAR, FRR, Confusion Matrix trong `src/metrics.py` |
| Không sử dụng API hộp đen làm giải pháp duy nhất | Toàn bộ pipeline nhận dạng từ trích xuất LBP, HOG đến KNN phân loại đều tự code bằng NumPy. Haar Cascade chỉ dùng hỗ trợ crop mặt |
| Khả năng chạy lại và hướng dẫn đầy đủ | Toàn bộ quy trình cài đặt và chạy thí nghiệm đã được tài liệu hóa chi tiết trong file README này |

---

## 10. Các vấn đề thường gặp & Cách xử lý

| Lỗi gặp phải | Nguyên nhân | Hướng khắc phục |
|---|---|---|
| `AttributeError: module cv2 has no attribute face` | Cài nhầm gói `opencv-python` | Gỡ ra cài lại bằng lệnh: `pip uninstall opencv-python` rồi chạy `pip install opencv-contrib-python`. |
| `Access denied for user 'root'` | Sai mật khẩu MySQL hoặc MySQL chưa chạy | Kiểm tra dịch vụ MySQL đã bật chưa, sau đó sửa đúng mật khẩu trong file `config.py`. |
| Camera Webapp bị đen hoặc không lên | Chọn sai chỉ số nguồn camera | Chỉnh lại `CAMERA_SOURCE = 0` hoặc 1, 2 trong `config.py` để đổi camera kết nối. |
| Điểm danh người lạ nhưng vẫn nhận diện nhầm | Ngưỡng $T$ quá cao | Giảm giá trị `UNKNOWN_THRESHOLD` (ví dụ từ 0.63 xuống 0.60) để tăng độ khắtखे của bộ nhận diện. |
