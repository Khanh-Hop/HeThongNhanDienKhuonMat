# =========================================================
# database.py
# Module xu ly tat ca thao tac voi co so du lieu MySQL
# =========================================================

import mysql.connector
from mysql.connector import Error
from datetime import datetime, date
from config import DB_CONFIG


def get_connection():
    """
    Tao va tra ve 1 ket noi toi MySQL.
    Moi ham thao tac DB se goi ham nay rieng (ket noi ngan han)
    de tranh loi 'mat ket noi' khi chuong trinh chay lau (vi du dang
    quet camera realtime).
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        print(f"[LOI] Khong the ket noi MySQL: {e}")
        return None


def init_database():
    """
    Tao database va 3 bang (students, attendance, users) neu chua ton tai.
    Ham nay cho phep chuong trinh tu khoi tao DB ma khong can chay
    file schema.sql bang tay (tien loi khi demo / vap dap).
    """
    try:
        # Buoc 1: ket noi MySQL server (chua chi dinh database) de tao database
        config_no_db = {k: v for k, v in DB_CONFIG.items() if k != "database"}
        conn = mysql.connector.connect(**config_no_db)
        cursor = conn.cursor()
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} "
            f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cursor.close()
        conn.close()

        # Buoc 2: ket noi lai vao dung database vua tao, tao bang
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_code VARCHAR(20) NOT NULL UNIQUE,
                full_name VARCHAR(100) NOT NULL,
                class_name VARCHAR(50),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id INT NOT NULL,
                attendance_date DATE NOT NULL,
                attendance_time TIME NOT NULL,
                confidence FLOAT,
                status VARCHAR(20) DEFAULT 'Co mat',
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE KEY unique_attendance_per_day (student_id, attendance_date)
            ) ENGINE=InnoDB
        """)

        # Them bang users de dang nhap phan quyen
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL,
                role VARCHAR(20) NOT NULL,
                student_id INT DEFAULT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            ) ENGINE=InnoDB
        """)

        # Chen admin mac dinh neu chua ton tai
        import hashlib
        admin_user = "admin"
        admin_pass_hash = hashlib.sha256("admin123".encode()).hexdigest()
        
        cursor.execute("SELECT id FROM users WHERE username = %s", (admin_user,))
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO users (username, password, role) VALUES (%s, %s, %s)",
                (admin_user, admin_pass_hash, "admin")
            )

        conn.commit()
        cursor.close()
        conn.close()
        print("[OK] Da khoi tao database va cac bang thanh cong.")
        return True
    except Error as e:
        print(f"[LOI] Khoi tao database that bai: {e}")
        return False


# ---------------------------------------------------------
# CRUD cho bang students
# ---------------------------------------------------------

def add_student(student_code, full_name, class_name):
    """Them 1 sinh vien moi, tu dong tao tai khoan va tra ve id vua tao hoac None neu loi."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO students (student_code, full_name, class_name) VALUES (%s, %s, %s)",
            (student_code, full_name, class_name)
        )
        new_id = cursor.lastrowid
        
        # Tu dong tao tai khoan sinh vien trong bang users
        import hashlib
        pass_hash = hashlib.sha256(student_code.encode()).hexdigest()
        cursor.execute(
            "INSERT INTO users (username, password, role, student_id) VALUES (%s, %s, %s, %s)",
            (student_code, pass_hash, "student", new_id)
        )
        
        conn.commit()
        return new_id
    except Error as e:
        print(f"[LOI] Khong the them sinh vien hoac tai khoan: {e}")
        if conn:
            conn.rollback()
        return None
    finally:
        cursor.close()
        conn.close()


def get_all_students():
    """Lay danh sach toan bo sinh vien, tra ve list cac dict."""
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students ORDER BY id")
        rows = cursor.fetchall()
        return rows
    except Error as e:
        print(f"[LOI] Khong the lay danh sach sinh vien: {e}")
        return []
    finally:
        cursor.close()
        conn.close()


def get_student_by_id(student_id):
    """Lay thong tin 1 sinh vien theo id."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students WHERE id = %s", (student_id,))
        return cursor.fetchone()
    except Error as e:
        print(f"[LOI] Khong the lay sinh vien: {e}")
        return None
    finally:
        cursor.close()
        conn.close()


# ---------------------------------------------------------
# CRUD cho bang attendance
# ---------------------------------------------------------

def mark_attendance(student_id, confidence):
    """
    Ghi nhan diem danh cho 1 sinh vien tai thoi diem hien tai.
    Nho UNIQUE KEY (student_id, attendance_date) trong bang attendance,
    neu sinh vien da diem danh trong ngay thi cap nhat lai gio moi nhat
    va do tin cay moi nhat thay vi tao ban ghi trung.
    """
    conn = get_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        now = datetime.now()
        cursor.execute(
            """INSERT INTO attendance
               (student_id, attendance_date, attendance_time, confidence, status)
               VALUES (%s, %s, %s, %s, %s)
               ON DUPLICATE KEY UPDATE
                   attendance_time = VALUES(attendance_time),
                   confidence = VALUES(confidence),
                   status = VALUES(status)""",
            (student_id, now.date(), now.time().strftime("%H:%M:%S"), confidence, "Co mat")
        )
        conn.commit()
        return True
    except Error as e:
        print(f"[LOI] Khong the ghi diem danh: {e}")
        return False
    finally:
        cursor.close()
        conn.close()


def get_attendance_by_date(target_date=None):
    """
    Lay danh sach diem danh trong 1 ngay (mac dinh la hom nay),
    JOIN voi bang students de co day du thong tin ten, lop, MSSV.
    """
    if target_date is None:
        target_date = date.today()
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """SELECT s.student_code, s.full_name, s.class_name,
                      a.attendance_date, a.attendance_time, a.confidence, a.status
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.attendance_date = %s
               ORDER BY a.attendance_time""",
            (target_date,)
        )
        return cursor.fetchall()
    except Error as e:
        print(f"[LOI] Khong the lay du lieu diem danh: {e}")
        return []
    finally:
        cursor.close()
        conn.close()


def get_attendance_range(start_date, end_date):
    """Lay diem danh trong 1 khoang ngay (phuc vu xuat bao cao Excel theo tuan/thang)."""
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """SELECT s.student_code, s.full_name, s.class_name,
                      a.attendance_date, a.attendance_time, a.confidence, a.status
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.attendance_date BETWEEN %s AND %s
               ORDER BY a.attendance_date, a.attendance_time""",
            (start_date, end_date)
        )
        return cursor.fetchall()
    except Error as e:
        print(f"[LOI] Khong the lay du lieu diem danh: {e}")
        return []
    finally:
        cursor.close()
        conn.close()


def verify_user(username, password):
    """Xac thuc username va password, tra ve thong tin user neu thanh cong."""
    import hashlib
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor(dictionary=True)
        pass_hash = hashlib.sha256(password.encode()).hexdigest()
        cursor.execute("""
            SELECT u.id, u.username, u.role, u.student_id, s.full_name
            FROM users u
            LEFT JOIN students s ON u.student_id = s.id
            WHERE u.username = %s AND u.password = %s
        """, (username, pass_hash))
        user = cursor.fetchone()
        return user
    except Error as e:
        print(f"[LOI] Loi xac thuc: {e}")
        return None
    finally:
        cursor.close()
        conn.close()


def get_student_stats(student_id):
    """Lay thong ke chuyên can cá nhân cua sinh vien."""
    conn = get_connection()
    if not conn:
        return {"attendance_rate": 0, "present": 0, "absent": 0, "logs": []}
    try:
        cursor = conn.cursor(dictionary=True)
        
        # 1. Lay lich su check-in cua rieng sinh vien nay
        cursor.execute("""
            SELECT attendance_date, attendance_time, confidence, status
            FROM attendance
            WHERE student_id = %s
            ORDER BY attendance_date DESC
        """, (student_id,))
        logs = cursor.fetchall()
        
        # Chuyen kieu date/time sang string de de dang chuyen JSON
        for l in logs:
            l["attendance_date"] = str(l["attendance_date"])
            l["attendance_time"] = str(l["attendance_time"])[:5]
            
        # Lay ngay tao sinh vien
        cursor.execute("SELECT DATE(created_at) as register_date FROM students WHERE id = %s", (student_id,))
        student_row = cursor.fetchone()
        register_date = student_row["register_date"] if student_row else None
        
        # 2. Tinh toan thong ke: Tỷ le chuyên can dua tren tong so ngay chuong trinh tung diem danh
        # ke tu khi sinh vien nay dang ky tai khoan
        if register_date:
            cursor.execute("""
                SELECT COUNT(DISTINCT attendance_date) as total_days 
                FROM attendance 
                WHERE attendance_date >= %s
            """, (register_date,))
            total_days_row = cursor.fetchone()
            total_days = total_days_row["total_days"] if total_days_row else 0
        else:
            total_days = 0
            
        present_count = len(logs)
        if total_days > 0:
            absent_count = max(0, total_days - present_count)
            attendance_rate = round((present_count / total_days) * 100, 1)
        else:
            absent_count = 0
            attendance_rate = 0.0
        
        return {
            "attendance_rate": attendance_rate,
            "present": present_count,
            "absent": absent_count,
            "total_days": total_days,
            "logs": logs
        }
    except Error as e:
        print(f"[LOI] Loi thong ke sinh vien: {e}")
        return {"attendance_rate": 0, "present": 0, "absent": 0, "logs": []}
    finally:
        cursor.close()
        conn.close()
