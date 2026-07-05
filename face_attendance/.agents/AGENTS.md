# Quy tắc dự án Face Attendance

## Thực thi lệnh Python/Pip trên Windows PowerShell
- Khi đề xuất hoặc tự động chạy lệnh Python hoặc Pip, hãy gọi trực tiếp thông qua đường dẫn thực thi của môi trường ảo `.venv`:
  - Lệnh Python: `.venv\Scripts\python.exe <tên_file.py>`
  - Lệnh Pip: `.venv\Scripts\pip.exe <lệnh_cài_đặt>`
- Tránh hướng dẫn người dùng kích hoạt môi trường ảo bằng `.venv/bin/activate` hoặc `.venv\Scripts\Activate.ps1` trừ khi họ yêu cầu rõ, vì cách gọi trực tiếp giúp tránh được lỗi phân quyền `ExecutionPolicy` của PowerShell.
