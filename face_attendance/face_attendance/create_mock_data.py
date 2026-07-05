import mysql.connector
import hashlib
from datetime import date, timedelta, datetime
import random
from config import DB_CONFIG

def create_mock_data():
    print("[INFO] Dang ket noi CSDL MySQL de tao du lieu mau...")
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
    except Exception as e:
        print(f"[LOI] Khong the ket noi CSDL: {e}")
        return

    # 1. Danh sach sinh vien mau
    mock_students = [
        {"code": "SV001", "name": "Nguyen Van An", "class": "D18_ATTT"},
        {"code": "SV002", "name": "Tran Thi Binh", "class": "D18_ATTT"},
        {"code": "SV003", "name": "Le Van Cuong", "class": "D18_KHMT"},
        {"code": "SV004", "name": "Pham Minh Duc", "class": "D18_KHMT"},
        {"code": "SV005", "name": "Hoang Nguyen Phuong Vy", "class": "D18_CNTT"}
    ]

    student_ids = []

    print("[INFO] Tao sinh vien mau va tai khoan sinh vien tuong ung...")
    for ms in mock_students:
        # Kiem tra xem sinh vien da ton tai chua
        cursor.execute("SELECT id FROM students WHERE student_code = %s", (ms["code"],))
        row = cursor.fetchone()
        if row:
            student_id = row[0]
            print(f"  Sinh vien {ms['code']} ({ms['name']}) da ton tai (ID={student_id}).")
            
            # Kiem tra xem da co tai khoan trong bang users chua, neu chua thi tao bo sung
            cursor.execute("SELECT id FROM users WHERE username = %s", (ms["code"],))
            if not cursor.fetchone():
                pass_hash = hashlib.sha256(ms["code"].encode()).hexdigest()
                cursor.execute(
                    "INSERT INTO users (username, password, role, student_id) VALUES (%s, %s, %s, %s)",
                    (ms["code"], pass_hash, "student", student_id)
                )
                print(f"    -> Da tao tai khoan dang nhap bo sung cho {ms['code']}.")
        else:
            # Them sinh vien moi
            cursor.execute(
                "INSERT INTO students (student_code, full_name, class_name, created_at) VALUES (%s, %s, %s, %s)",
                (ms["code"], ms["name"], ms["class"], datetime.now() - timedelta(days=10))
            )
            student_id = cursor.lastrowid
            
            # Tao tai khoan dang nhap tuong ung
            pass_hash = hashlib.sha256(ms["code"].encode()).hexdigest()
            cursor.execute(
                "INSERT INTO users (username, password, role, student_id) VALUES (%s, %s, %s, %s)",
                (ms["code"], pass_hash, "student", student_id)
            )
            print(f"  Da them sinh vien {ms['code']} | TK: {ms['code']} / MK: {ms['code']}.")
            
        student_ids.append((student_id, ms["code"]))

    # Kiem tra lai tai khoan admin de chac chan
    admin_user = "admin"
    admin_pass_hash = hashlib.sha256("admin123".encode()).hexdigest()
    cursor.execute("SELECT id FROM users WHERE username = %s", (admin_user,))
    if not cursor.fetchone():
        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (%s, %s, %s)",
            (admin_user, admin_pass_hash, "admin")
        )
        print("  Da tao lai tai khoan admin mac dinh.")
    else:
        # Reset lai password cho admin luon de dam bao khong bi nham mat khau cu
        cursor.execute(
            "UPDATE users SET password = %s WHERE username = %s",
            (admin_pass_hash, admin_user)
        )
        print("  Da dong bo mat khau admin la admin123.")

    conn.commit()

    # 2. Tao lich su diem danh mau trong 5 ngay qua
    print("[INFO] Tao lich su diem danh mau cho 5 ngay gan day...")
    today = date.today()
    days = [today - timedelta(days=i) for i in range(5)]
    
    attendance_count = 0
    for day in days:
        # Bo qua chu nhat de giong thuc te di hoc
        if day.weekday() == 6:
            continue
            
        for s_id, s_code in student_ids:
            should_attend = True
            if s_code == "SV002" and day == today - timedelta(days=1):
                should_attend = False
            elif s_code == "SV003" and day in [today - timedelta(days=1), today - timedelta(days=3)]:
                should_attend = False
            elif s_code == "SV005" and day in [today - timedelta(days=0), today - timedelta(days=2), today - timedelta(days=4)]:
                should_attend = False

            if should_attend:
                # Kiem tra xem ban ghi da ton tai chua
                cursor.execute(
                    "SELECT id FROM attendance WHERE student_id = %s AND attendance_date = %s",
                    (s_id, day)
                )
                if cursor.fetchone():
                    continue
                
                # Tao gio ngau nhien tu 07:30 den 08:15 sang
                rand_minute = random.randint(30, 59) if random.random() > 0.5 else random.randint(0, 15)
                hour = 7 if rand_minute >= 30 else 8
                time_str = f"{hour:02d}:{rand_minute:02d}:{random.randint(10,59):02d}"
                confidence = round(random.uniform(82.0, 96.5), 1)
                
                cursor.execute(
                    "INSERT INTO attendance (student_id, attendance_date, attendance_time, confidence, status) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (s_id, day, time_str, confidence, "Co mat")
                )
                attendance_count += 1

    conn.commit()
    cursor.close()
    conn.close()
    print(f"[OK] Da hoan tat! Da them {attendance_count} luot diem danh.")

if __name__ == "__main__":
    create_mock_data()
