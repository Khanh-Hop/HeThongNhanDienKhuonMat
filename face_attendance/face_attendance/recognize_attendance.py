# =========================================================
# recognize_attendance.py  [CU - CHI GIU DE DOI CHIEU]
# =========================================================
# LUU Y CHAM MON: File nay dung cv2.face.LBPHFaceRecognizer (API HOP DEN).
# Ban demo CHINH dung pipeline tu cai: face_attendance/recognize_pipeline.py
# (crop mat bang Haar -> HE+Gaussian -> LBP+HOG tu cai -> KNN tu cai + nguong T).
# =========================================================
#
# Chuc nang: Mo camera, nhan dien khuon mat theo thoi gian thuc
# bang mo hinh LBPH da huan luyen, doi chieu voi database va
# tu dong ghi nhan diem danh.

import cv2
import os
from config import (TRAINER_FILE, HAAR_CASCADE_PATH, CAMERA_SOURCE,
                     CONFIDENCE_THRESHOLD, MIN_FACE_SIZE, FACE_SIZE)
from database import get_student_by_id, mark_attendance, get_all_students
from image_processing import preprocess_face


def run_recognition():
    if not os.path.exists(TRAINER_FILE):
        print("[LOI] Chua tim thay mo hinh da huan luyen. "
              "Hay chay create_dataset.py roi train_model.py truoc.")
        return

    # Nap mo hinh LBPH da huan luyen va bo phat hien khuon mat Haar Cascade
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(TRAINER_FILE)
    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cam = cv2.VideoCapture(CAMERA_SOURCE)
    if not cam.isOpened():
        print(f"[LOI] Khong mo duoc camera/nguon video: {CAMERA_SOURCE}")
        print("[GOI Y] Neu dung dien thoai qua wifi, kiem tra lai:")
        print("        - Dien thoai va may tinh co cung 1 mang wifi khong?")
        print("        - App tren dien thoai da bam 'Start server' chua?")
        print("        - URL trong config.py da dung chua (vi du http://192.168.1.5:8080/video)?")
        return
    cam.set(3, 640)
    cam.set(4, 480)

    # Cache thong tin sinh vien de khong phai truy van DB lien tuc moi frame
    students_cache = {s["id"]: s for s in get_all_students()}
    # Ghi nho nhung id da diem danh thanh cong trong phien chay nay,
    # de khong hien thong bao "Diem danh thanh cong" lap lai moi frame
    already_marked_this_session = set()

    print("[INFO] Dang nhan dien... Nhan 'q' de thoat.")

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[LOI] Khong doc duoc hinh tu camera.")
            break

        # Lat nguoc khung hinh theo truc ngang (fix camera bi lat nguoc)
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # scaleFactor=1.1 (quet ki hon), minNeighbors=4 (nhat hon mot chut),
        # minSize=(100,100) (chi phat hien mat co kich thuoc tu 100px tro len
        # -> khung to hon, bo qua cac vung mat qua nho / o xa)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                                minSize=(100, 100))

        for (x, y, w, h) in faces:
            # Ve khung day hon (3px thay vi 2px) de nhin ro hon
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

            # Ap dung tien xu ly anh truoc khi nhan dien
            face_img = preprocess_face(gray, x, y, w, h, target_size=FACE_SIZE)
            if face_img is None:
                continue

            # recognizer.predict tra ve (label, distance)
            student_id, distance = recognizer.predict(face_img)

            if distance < CONFIDENCE_THRESHOLD:
                student = students_cache.get(student_id)
                if student:
                    # Chuyen doi khoang cach sang do tin cay tu 0-100%
                    accuracy_percent = round(max(0.0, min(100.0, 100.0 - (distance - 15) * 0.7)), 1)
                    label = f"{student['full_name']} ({accuracy_percent}%)"

                    # Ghi diem danh vao DB (ham tu xu ly trung lap trong ngay)
                    if student_id not in already_marked_this_session:
                        success = mark_attendance(student_id, accuracy_percent)
                        already_marked_this_session.add(student_id)
                        if success:
                            print(f"[DIEM DANH] {student['full_name']} - {student['student_code']} "
                                  f"- do tin cay {accuracy_percent}%")
                        else:
                            print(f"[INFO] {student['full_name']} da diem danh truoc do trong hom nay.")

                    color = (0, 255, 0)
                else:
                    label = "Khong xac dinh (chua co trong DB)"
                    color = (0, 0, 255)
            else:
                label = "Khong nhan dien duoc"
                color = (0, 0, 255)

            # Ve nen den mo phia sau chu de de doc hon
            (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
            cv2.rectangle(frame, (x, y - th - 14), (x + tw, y), (0, 0, 0), -1)
            cv2.putText(frame, label, (x, y - 8), font, 0.7, color, 2)

        cv2.imshow("Diem danh bang nhan dien khuon mat - Nhan q de thoat", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()