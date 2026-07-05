# =========================================================
# train_model.py  [CU - CHI GIU DE DOI CHIEU]
# =========================================================
# LUU Y CHAM MON: File nay dung cv2.face.LBPHFaceRecognizer (API HOP DEN)
# nen KHONG duoc tinh la phan thuat toan tu cai. Phan chinh cua do an da
# thay bang PIPELINE TU CAI:
#   - Xay feature database : python build_feature_database.py
#   - Nhan dien demo        : python face_attendance/recognize_pipeline.py
#   - Thuat toan loi        : src/ (LBP, HOG, KNN, metrics tu cai)
# File nay chi giu lai de so sanh/doi chieu voi baseline OpenCV neu can.
# =========================================================
#
# Chuc nang: Doc toan bo anh trong dataset/, trich xuat nhan (label)
# tu ten file, va huan luyen mo hinh nhan dien khuon mat LBPH.

import cv2
import numpy as np
import os
from PIL import Image
from config import DATASET_DIR, TRAINER_DIR, TRAINER_FILE, HAAR_CASCADE_PATH, FACE_SIZE
from image_processing import preprocess_face


def get_images_and_labels(dataset_path):
    """
    Duyet qua tat ca file trong dataset/, voi quy uoc ten file
    'User.<student_id>.<so_thu_tu>.jpg':
      - Doc anh, chuyen ve numpy array (muc xam)
      - Dung lai Haar Cascade de cat chinh xac vung mat (phong truong hop
        anh dataset co lan nen)
      - Tra ve 2 danh sach song song: face_samples (du lieu anh) va ids (nhan)
    """
    image_paths = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path)
                   if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    face_samples = []
    ids = []

    for image_path in image_paths:
        # Mo anh va ep ve dang xam ('L' = grayscale 8-bit trong thu vien PIL)
        gray_img = Image.open(image_path).convert('L')
        img_numpy = np.array(gray_img, 'uint8')

        # Lay student_id tu ten file: vi du "User.3.15.jpg" -> id = 3
        filename = os.path.basename(image_path)
        try:
            student_id = int(filename.split(".")[1])
        except (IndexError, ValueError):
            print(f"[CANH BAO] Bo qua file ten khong dung quy uoc: {filename}")
            continue

        # Neu anh da co kich thuoc chuan FACE_SIZE, su dung luon
        if img_numpy.shape == FACE_SIZE:
            face_samples.append(img_numpy)
            ids.append(student_id)
        else:
            # Neu chua duoc tien xu ly, detect va tien xu ly
            faces = face_detector.detectMultiScale(img_numpy)
            if len(faces) == 0:
                # Fallback: neu anh dataset bi crop qua sat, cuong che tien xu ly va resize
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                face_clahe = clahe.apply(img_numpy)
                face_filtered = cv2.bilateralFilter(face_clahe, 9, 75, 75)
                face_resized = cv2.resize(face_filtered, FACE_SIZE, interpolation=cv2.INTER_AREA)
                face_samples.append(face_resized)
                ids.append(student_id)
            else:
                for (x, y, w, h) in faces:
                    face_img = preprocess_face(img_numpy, x, y, w, h, target_size=FACE_SIZE)
                    if face_img is not None:
                        face_samples.append(face_img)
                        ids.append(student_id)

    return face_samples, ids


def train():
    """Huan luyen mo hinh LBPH tu du lieu trong dataset/ va luu ra file .yml"""
    os.makedirs(TRAINER_DIR, exist_ok=True)

    print("[INFO] Dang doc du lieu anh va huan luyen mo hinh, vui long doi...")
    faces, ids = get_images_and_labels(DATASET_DIR)

    if len(faces) == 0:
        print("[LOI] Khong tim thay du lieu khuon mat nao trong thu muc dataset/. "
              "Hay chay create_dataset.py truoc.")
        return

    # LBPHFaceRecognizer: thuat toan nhan dien dua tren histogram cua
    # cac mau nhi phan cuc bo (Local Binary Pattern) quanh moi pixel.
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_FILE)

    num_people = len(set(ids))
    print(f"[OK] Da huan luyen xong voi {len(faces)} anh cua {num_people} nguoi.")
    print(f"[OK] Mo hinh duoc luu tai: {TRAINER_FILE}")


if __name__ == "__main__":
    train()
