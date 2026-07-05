# =========================================================
# main.py
# Menu chinh dieu khien toan bo he thong diem danh
# =========================================================

from datetime import date, timedelta
from database import init_database, get_all_students
from create_dataset import register_new_student
from train_model import train
from recognize_attendance import run_recognition
from export_excel import export_daily_attendance, export_range_attendance


def print_menu():
    print("\n" + "=" * 55)
    print("   HE THONG DIEM DANH BANG NHAN DANG KHUON MAT")
    print("=" * 55)
    print("1. Khoi tao / kiem tra database")
    print("2. Dang ky sinh vien moi (chup anh khuon mat)")
    print("3. Huan luyen mo hinh nhan dien")
    print("4. Bat dau diem danh (mo camera)")
    print("5. Xem danh sach sinh vien")
    print("6. Xuat file Excel diem danh hom nay")
    print("7. Xuat file Excel diem danh 7 ngay gan day")
    print("0. Thoat")
    print("=" * 55)


def main():
    while True:
        print_menu()
        choice = input("Chon chuc nang: ").strip()

        if choice == "1":
            init_database()
        elif choice == "2":
            register_new_student()
        elif choice == "3":
            train()
        elif choice == "4":
            run_recognition()
        elif choice == "5":
            students = get_all_students()
            print(f"\n--- Danh sach sinh vien ({len(students)} nguoi) ---")
            for s in students:
                print(f"  ID={s['id']} | {s['student_code']} | {s['full_name']} | {s['class_name']}")
        elif choice == "6":
            export_daily_attendance()
        elif choice == "7":
            end = date.today()
            start = end - timedelta(days=7)
            export_range_attendance(start, end)
        elif choice == "0":
            print("Tam biet!")
            break
        else:
            print("[CANH BAO] Lua chon khong hop le, vui long thu lai.")


if __name__ == "__main__":
    main()
