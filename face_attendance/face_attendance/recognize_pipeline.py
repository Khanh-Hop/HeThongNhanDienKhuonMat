"""
recognize_pipeline.py
=====================
Demo nhan dien + diem danh dung PIPELINE TU CAI (khong dung LBPHFaceRecognizer).

Luong:
    webcam frame
      -> Haar Cascade phat hien + crop mat        (OpenCV chi lam phat hien)
      -> pipeline tu cai (HE + Gaussian -> LBP+HOG) trong src/
      -> KNN tu cai + nguong T
      -> neu distance <= T: ghi diem danh; nguoc lai: hien "UNKNOWN", khong ghi

Truoc khi chay: python build_model_files.py  (tao thu muc models/)
OpenCV o day chi dung de mo camera va phat hien khuon mat (hop le cho demo).
"""

import os
import sys
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_HERE, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config
from pipeline_adapter import load_model_dir
from database import get_all_students, mark_attendance
from image_processing import preprocess_face

# Nguong T mac dinh; None = dung gia tri trong models/threshold.json
DEFAULT_THRESHOLD = None


def run(threshold=DEFAULT_THRESHOLD):
    if not os.path.exists(os.path.join(config.MODELS_DIR, "train_features.npy")):
        print("[LOI] Chua co model tu cai. Chay: python build_model_files.py")
        return

    adapter = load_model_dir(config.MODELS_DIR, k=None, threshold=threshold)
    face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
    students = {s["id"]: s for s in get_all_students()}

    cam = cv2.VideoCapture(config.CAMERA_SOURCE)
    if not cam.isOpened():
        print(f"[LOI] Khong mo duoc camera: {config.CAMERA_SOURCE}")
        return
    print("[INFO] Nhan dien bang pipeline tu cai. Nhan 'q' de thoat.")

    marked = set()
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))

        for (x, y, w, h) in faces:
            # QUAN TRONG: tien xu ly CLAHE+Bilateral GIONG HET luc dang ky anh
            face_crop = preprocess_face(gray, x, y, w, h, target_size=config.FACE_SIZE)
            if face_crop is None:
                continue
            label, dist, is_known = adapter.predict_face(face_crop)

            if is_known:
                student = students.get(label)
                name = student["full_name"] if student else f"ID {label}"
                conf = adapter.calculate_confidence(dist)
                text = f"{name} ({conf}%)"
                color = (16, 185, 129)
                if label not in marked:
                    mark_attendance(label, conf)
                    marked.add(label)
                    print(f"[DIEM DANH] {name}  d={dist:.3f}")
            else:
                text = f"UNKNOWN (d={dist:.2f})"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            cv2.putText(frame, text, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Demo pipeline tu cai - nhan q de thoat", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
