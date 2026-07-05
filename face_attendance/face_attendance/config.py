# =========================================================
# config.py
# Cau hinh chung cho toan bo he thong
# =========================================================

# ---- Cau hinh ket noi MySQL ----
# Doi lai thong tin nay cho phu hop voi may cua ban
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "123456789",   # <-- THAY MAT KHAU MYSQL CUA BAN VAO DAY
    "database": "face_attendance_db",
    "port": 3306
}

# ---- Cau hinh thu muc ----
DATASET_DIR = "dataset"        # Noi luu anh khuon mat thu thap duoc
TRAINER_DIR = "trainer"        # (CU) noi luu model LBPH - khong con dung
TRAINER_FILE = "trainer/trainer.yml"   # (CU) chi con cho train_model.py doi chieu
EXPORT_DIR = "exports"         # Noi luu file Excel xuat ra

# ---- Cau hinh PIPELINE TU CAI (thay cho LBPH) ----
# Model tu cai do build_model_files.py tao ra: 5 file trong thu muc MODELS_DIR
# (train_features.npy, train_labels.npy, label_map.json, knn_config.json,
# threshold.json) THAY the hoan toan cho trainer.yml (LBPHFaceRecognizer).
# Web app dung cac file nay + KNN tu cai de nhan dien, khong dung API hop den.
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
MODELS_DIR = _os.path.join(_HERE, "models")
FEATURE_MODEL = "M5"           # mo hinh dac trung mac dinh (HE+Gaussian -> LBP+HOG)
KNN_K = 3                      # so lang gieng KNN mac dinh (co the bi ghi de boi knn_config.json)
UNKNOWN_THRESHOLD = 0.63       # nguong T mac dinh (co the bi ghi de boi threshold.json)

# ---- Cau hinh camera & nhan dang ----
# CAMERA_SOURCE co the la:
#   - SO NGUYEN (0, 1, 2...) -> dung webcam gan truc tiep vao may tinh
#   - CHUOI URL                -> dung dien thoai lam webcam qua WiFi
#
# === CHON 1 TRONG 2 DONG DUOI, XOA DAU # O DAU DONG BAN MUON DUNG ===
#
CAMERA_SOURCE = 0
#
# [TUY CHON 2] Dung dien thoai qua WiFi (IP Webcam / DroidCam):
# Huong dan: Mo app "IP Webcam" tren dien thoai -> Start server
#            -> lay dia chi hien thi (vd 192.168.1.5) -> dien vao duoi
#CAMERA_SOURCE = "http://192.168.1.2:8080/video"  # <-- THAY IP DIEN THOAI CUA BAN

FACE_SAMPLES_PER_PERSON = 60     # So anh mau thu thap cho moi nguoi
CONFIDENCE_THRESHOLD = 100       # Nguong "khoang cach" LBPH: cang THAP cang giong
                                  # (LBPH tra ve confidence la khoang cach, < threshold moi nhan la khop)
MIN_FACE_SIZE = (80, 80)         # Kich thuoc khuon mat nho nhat de nhan dien (px)
FACE_SIZE = (128, 128)           # Kich thuoc anh khuon mat sau khi chuan hoa

# Haar Cascade dung de phat hien khuon mat (dung file local)
import cv2
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
HAAR_CASCADE_PATH = os.path.join(_HERE, "haarcascade_frontalface_default.xml")
