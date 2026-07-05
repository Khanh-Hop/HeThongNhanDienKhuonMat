import os
import time
import threading
import cv2
import unicodedata
from datetime import datetime, date
from flask import Flask, render_template, Response, jsonify, request, send_file, session, redirect, url_for, flash
import numpy as np
import base64

# Import cac module cua he thong hien co
import config
from database import (
    init_database, add_student, get_all_students, get_student_by_id,
    mark_attendance, get_attendance_by_date, get_attendance_range,
    verify_user, get_student_stats
)
from export_excel import export_daily_attendance, export_range_attendance
from image_processing import (
    preprocess_face, get_processing_steps,
    sweep_skin, sweep_haar, sweep_bilateral, sweep_lbp
)
# Pipeline TU CAI (thay cho LBPHFaceRecognizer hop den)
# Model = 5 file trong models/ (train_features.npy, train_labels.npy,
# label_map.json, knn_config.json, threshold.json) thay cho trainer.yml
from pipeline_adapter import load_model_dir
from build_model_files import build as build_model_files

app = Flask(__name__)
app.secret_key = "face_attendance_secret_key_987654321"
app.debug = True

# --- Quan ly camera toan cuc de tranh xung dot tranh chap nguon luc ---
class CameraManager:
    def __init__(self):
        self.cap = None
        self.lock = threading.Lock()
        self.mode = "recognition"      # "recognition" | "registration" | "idle"
        self.current_student_id = None
        self.registration_count = 0
        self.is_running = True
        self.frame = None
        self.ret = False
        
        # Thread doc anh tu camera lien tuc o background
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                with self.lock:
                    # Khoi tao camera
                    self.cap = cv2.VideoCapture(config.CAMERA_SOURCE)
                    self.cap.set(3, 640)
                    self.cap.set(4, 480)
                time.sleep(0.5)
                continue

            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    # Lat nguoc de giong soi guong va dong nhat
                    self.frame = cv2.flip(frame, 1)
            else:
                with self.lock:
                    if self.cap:
                        self.cap.release()
                    self.cap = None
                time.sleep(1.0)
            time.sleep(0.03)  # ~30 FPS

    def get_frame(self):
        with self.lock:
            if self.ret and self.frame is not None:
                return self.frame.copy()
            return None

    def start_registration(self, student_id):
        with self.lock:
            self.mode = "registration"
            self.current_student_id = student_id
            self.registration_count = 0

    def stop_registration(self):
        with self.lock:
            self.mode = "recognition"
            # Giữ nguyên current_student_id và registration_count để frontend kịp đọc trạng thái hoàn tất (60/60).
            # Chúng sẽ được reset về 0 khi bắt đầu phiên đăng ký mới.

    def release(self):
        self.is_running = False
        with self.lock:
            if self.cap:
                self.cap.release()
                self.cap = None

# Khoi tao camera_manager chi trong tien trinh con xu ly request (de tranh xung dot camera khi debug=True)
import os
camera_manager = None
if os.environ.get('WERKZEUG_RUN_MAIN') == 'true' or not app.debug:
    camera_manager = CameraManager()
else:
    # Lớp gia lap cho tien trinh cha de tranh loi AttributeError luc import
    class DummyCameraManager:
        def __init__(self):
            self.mode = "idle"
            self.current_student_id = None
            self.registration_count = 0
            self.ret = False
            self.frame = None
        def get_frame(self): return None
        def start_registration(self, student_id): pass
        def stop_registration(self): pass
        def release(self): pass
    camera_manager = DummyCameraManager()

# --- State luu tru buoc xử lý ảnh gần nhất de gui len Web UI ---
last_processing_state = {
    "status": "no_face",  # "no_face" | "has_face"
    "student_name": None,
    "confidence": None,
    "steps": None,
    "last_seen": 0
}


def ascii_label(text):
    """OpenCV putText khong ve Unicode tot, nen doi ten ve ASCII de hien thi ro."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKD", str(text))
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return ascii_text or str(text)


def student_display_label(student):
    """Nhan ngan gon, ro rang tren khung camera: MSSV - Ten khong dau."""
    code = ascii_label(student.get("student_code", "")).strip()
    name = ascii_label(student.get("full_name", "")).strip()
    if code and name:
        return f"{code} - {name}"
    return name or code or f"ID {student.get('id', '')}"

# --- Bo nho cache cache ten sinh vien de giam truy van DB ---
students_cache = {}
def refresh_students_cache():
    global students_cache
    students_cache = {s["id"]: s for s in get_all_students()}

# --- Bo nhan dien PIPELINE TU CAI (LBP+HOG+KNN), thay cho LBPHFaceRecognizer ---
# Nap feature database 1 lan; reload sau khi train lai. Neu chua co DB thi = None.
recognizer_adapter = None
def get_adapter(force_reload=False):
    """Tra ve PipelineAdapter dang hoat dong (nap tu thu muc models/)."""
    global recognizer_adapter
    if recognizer_adapter is None or force_reload:
        try:
            recognizer_adapter = load_model_dir(config.MODELS_DIR)
        except FileNotFoundError:
            recognizer_adapter = None
    return recognizer_adapter

# --- Generator phat luong video livestream ---
def generate_frames(show_labels=True):
    face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)

    # Bo nhan dien = pipeline TU CAI (models/ + KNN), khong dung LBPH
    adapter = get_adapter()

    font = cv2.FONT_HERSHEY_SIMPLEX
    refresh_students_cache()
    
    # Cache kết quả nhận dạng để chạy giãn cách nâng cao hiệu năng
    last_faces = []
    last_results = []
    already_marked_this_frame_session = {}
    frame_count = 0

    while True:
        frame = camera_manager.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"[DEBUG] Mode: {camera_manager.mode}, Student: {camera_manager.current_student_id}, Count: {camera_manager.registration_count}")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Che do Nhan dien / Diem danh (Default)
        if camera_manager.mode == "recognition":
            # Tai lai bo nhan dien neu vua train xong (models/ thay doi)
            if adapter is None:
                adapter = get_adapter()

            # Nhận dạng giãn cách: chỉ quét Haar Cascade & chạy nhận diện mỗi 5 khung hình
            if frame_count % 5 == 0 or frame_count == 1:
                faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(150, 150))
                last_faces = faces
                last_results = []
                
                if len(faces) == 0:
                    # Neu sau 2s khong co ai, xoa bot hien thi buoc xu ly de UI tron hon
                    if time.time() - last_processing_state["last_seen"] > 2.0:
                        last_processing_state["status"] = "no_face"
                else:
                    # Phat hien co mat
                    last_processing_state["last_seen"] = time.time()
                    
                    for (x, y, w, h) in faces:
                        if not show_labels:
                            label = "Phat hien khuon mat"
                            color = (6, 182, 212)
                            last_results.append((label, color))
                            continue

                        label = "Unknown"
                        color = (239, 68, 68)

                        if adapter is not None:
                            # QUAN TRONG: phai tien xu ly CLAHE+Bilateral GIONG HET
                            # luc dang ky anh (preprocess_face)
                            face_crop = preprocess_face(gray, x, y, w, h, target_size=config.FACE_SIZE)
                            if face_crop is None or face_crop.size == 0:
                                last_results.append((label, color))
                                continue
                            student_id, distance, is_known = adapter.predict_face(face_crop)
                            print(f"[DEBUG] student_id={student_id} distance={distance:.3f} is_known={is_known} threshold={adapter.clf.threshold}")

                            if is_known:
                                student = students_cache.get(student_id)
                                if student:
                                    # Quy doi khoangcach -> do tin cay
                                    accuracy_percent = adapter.calculate_confidence(distance)
                                    label = f"{student_display_label(student)} ({accuracy_percent}%)"
                                    color = (16, 185, 129)  # Green color

                                    # Ghi nhan diem danh neu cach nhau 15s trong phien web
                                    last_marked = already_marked_this_frame_session.get(student_id, 0)
                                    if time.time() - last_marked > 15:
                                        success = mark_attendance(student_id, accuracy_percent)
                                        already_marked_this_frame_session[student_id] = time.time()

                                    # Cap nhat anh pipeline cho visualizer
                                    steps = get_processing_steps(frame, x, y, w, h, target_size=config.FACE_SIZE)
                                    if steps:
                                        last_processing_state["status"] = "has_face"
                                        last_processing_state["student_name"] = student["full_name"]
                                        last_processing_state["confidence"] = accuracy_percent
                                        last_processing_state["steps"] = steps
                                else:
                                    label = "Unknown ID"
                                    color = (239, 68, 68)  # Red
                            else:
                                # Khoang cach > nguong T -> nguoi la
                                label = "NGUOI LA (unknown)"
                                color = (239, 68, 68)
                        else:
                            label = "Chua co feature DB - hay train"
                            color = (245, 158, 11)  # Orange
                        
                        last_results.append((label, color))

            # Vẽ kết quả đã cache lên từng frame (cho cả khung hình trung gian để hiển thị mượt mà)
            for idx, (x, y, w, h) in enumerate(last_faces):
                if idx < len(last_results):
                    label, color = last_results[idx]
                else:
                    label, color = "Phat hien khuon mat", (6, 182, 212)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
                cv2.rectangle(frame, (x, y - th - 12), (x + tw, y), (15, 23, 42), -1)
                cv2.putText(frame, label, (x, y - 6), font, 0.6, color, 2)

        # 2. Che do chup anh dang ky sinh vien
        elif camera_manager.mode == "registration":
            student_id = camera_manager.current_student_id
            student = get_student_by_id(student_id)
            
            if student:
                # Quet mat va lay mẫu nhanh
                faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(150, 150))
                
                # Ve thong bao len frame
                cv2.putText(frame, f"DANG DANG KY: {student_display_label(student).upper()}", (20, 40), font, 0.7, (6, 182, 212), 2)
                cv2.putText(frame, f"Tien do: {camera_manager.registration_count}/{config.FACE_SAMPLES_PER_PERSON}", (20, 70), font, 0.7, (16, 185, 129), 2)

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (6, 182, 212), 3)  # Cyan box
                    
                    # Chup mat
                    face_img = preprocess_face(gray, x, y, w, h, target_size=config.FACE_SIZE)
                    if face_img is not None:
                        camera_manager.registration_count += 1
                        count = camera_manager.registration_count
                        
                        # Luu file
                        os.makedirs(config.DATASET_DIR, exist_ok=True)
                        file_path = os.path.join(config.DATASET_DIR, f"User.{student_id}.{count}.jpg")
                        cv2.imwrite(file_path, face_img)
                        
                        # Stop neu du 60 anh
                        if count >= config.FACE_SAMPLES_PER_PERSON:
                            camera_manager.stop_registration()
                            break
                        
                        # Delay nhe de nguoi dung xoay mat
                        time.sleep(0.08)

        # 3. Tam dung sau khi da ghi diem danh de tranh quet lap lai lien tuc
        elif camera_manager.mode == "idle":
            status_label = "DA GHI DIEM DANH - BAM KET NOI LAI DE QUET TIEP"
            (tw, th), _ = cv2.getTextSize(status_label, font, 0.7, 2)
            cv2.rectangle(frame, (20, 20), (30 + tw, 55), (15, 23, 42), -1)
            cv2.putText(frame, status_label, (25, 45), font, 0.7, (16, 185, 129), 2)

        # Encode anh
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

# --- PHÂN QUYỀN & XÁC THỰC NGƯỜI DÙNG (MIDDLEWARE) ---

@app.before_request
def enforce_auth():
    # Các endpoint công khai không cần đăng nhập
    public_endpoints = ['index', 'login', 'static']
    
    endpoint = request.endpoint
    if not endpoint:
        return
        
    # Nếu chưa đăng nhập và truy cập trang riêng tư -> Chuyển hướng về login
    if 'username' not in session and endpoint not in public_endpoints:
        return redirect(url_for('login'))
        
    # Nếu là Sinh viên và truy cập trang quản trị của Giảng viên -> Chuyển hướng về trang cá nhân
    if 'username' in session and session.get('role') == 'student':
        allowed_endpoints_for_student = [
            'student_dashboard', 'api_student_stats', 
            'api_student_self_checkin', 'api_student_self_checkin_server',
            'video_feed', 'logout', 'index'
        ]
        if endpoint not in allowed_endpoints_for_student:
            return redirect(url_for('student_dashboard'))

# --- ROUTES WEB GIAO DIEN ---

@app.route('/')
def index():
    """Trang chủ chính của hệ thống."""
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Trang đăng nhập."""
    if 'username' in session:
        if session.get('role') == 'admin':
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('student_dashboard'))
            
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        user = verify_user(username, password)
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            session['student_id'] = user['student_id']
            session['full_name'] = user['full_name'] or user['username']
            
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('student_dashboard'))
        else:
            error = "Tên đăng nhập hoặc mật khẩu không chính xác."
            
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    """Đăng xuất tài khoản."""
    session.clear()
    return redirect(url_for('index'))

@app.route('/admin/dashboard')
def admin_dashboard():
    """Trang giám sát điểm danh tập trung của Giảng viên."""
    return render_template('dashboard.html')

@app.route('/students')
def students():
    """Trang quản trị danh sách sinh viên."""
    return render_template('students.html')

@app.route('/train')
def train_page():
    """Trang huấn luyện mô hình."""
    return render_template('train.html')

@app.route('/history')
def history_page():
    """Trang lịch sử điểm danh."""
    return render_template('history.html')

@app.route('/playground')
def playground():
    """Trang khảo sát tham số dành cho giảng viên/admin."""
    return render_template('playground.html')

@app.route('/api/playground/sweep', methods=['POST'])
def api_playground_sweep():
    """API chạy khảo sát tham số song song (3 giá trị)."""
    data = request.json or {}
    image_b64 = data.get('image')
    technique = data.get('technique', 'haar')
    
    # 1. Lấy ảnh đầu vào
    img = None
    if image_b64:
        try:
            img_data = base64.b64decode(image_b64)
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception as e:
            return jsonify({"status": "error", "message": f"Dữ liệu ảnh tải lên bị lỗi: {e}"})
    else:
        # Đọc từ live webcam hiện hành
        img = camera_manager.get_frame()
        if img is None:
            return jsonify({"status": "error", "message": "Không tìm thấy camera hoạt động và không có ảnh tải lên. Vui lòng kích hoạt camera hoặc tải tệp ảnh lên."})
            
    if img is None or img.size == 0:
        return jsonify({"status": "error", "message": "Hình ảnh xử lý không hợp lệ hoặc bị rỗng."})
        
    try:
        # 2. Thực hiện sweep dựa trên kỹ thuật đã chọn
        if technique == 'skin':
            results, stats, comment = sweep_skin(img)
        elif technique == 'haar':
            results, stats, comment = sweep_haar(img)
        elif technique == 'bilateral':
            results, stats, comment = sweep_bilateral(img)
        elif technique == 'lbp':
            results, stats, comment = sweep_lbp(img)
        else:
            return jsonify({"status": "error", "message": "Phương pháp khảo sát không hợp lệ."})
            
        return jsonify({
            "status": "success",
            "results": results,
            "stats": stats,
            "comment": comment
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": f"Lỗi hệ thống khi xử lý: {str(e)}"})


@app.route('/student/dashboard')
def student_dashboard():
    """Trang cá nhân của sinh viên."""
    student_id = session.get('student_id')
    student = get_student_by_id(student_id)
    student_class = student['class_name'] if student else "N/A"
    return render_template('student_dashboard.html', student_class=student_class)

# --- STREAMS ---

@app.route('/video_feed')
def video_feed():
    show_labels = request.args.get('show_labels', 'true').lower() == 'true'
    return Response(generate_frames(show_labels=show_labels), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/register_feed/<int:student_id>')
def register_feed(student_id):
    camera_manager.start_registration(student_id)
    return Response(generate_frames(show_labels=True), mimetype='multipart/x-mixed-replace; boundary=frame')

# --- API ENDPOINTS ---

@app.route('/api/students', methods=['GET'])
def api_get_students():
    rows = get_all_students()
    for r in rows:
        if r.get("created_at"):
            r["created_at"] = r["created_at"].strftime("%d/%m/%Y %H:%M")
    return jsonify(rows)

@app.route('/api/students/add', methods=['POST'])
def api_add_student():
    data = request.json
    code = data.get('student_code', '').strip()
    name = data.get('full_name', '').strip()
    class_name = data.get('class_name', '').strip()
    
    if not code or not name:
        return jsonify({"status": "error", "message": "MSSV và Họ tên không được để trống."})
        
    student_id = add_student(code, name, class_name)
    if student_id is None:
        return jsonify({"status": "error", "message": "Mã số sinh viên đã tồn tại."})
        
    refresh_students_cache()
    return jsonify({"status": "success", "student_id": student_id})

@app.route('/api/register_status/<int:student_id>')
def api_register_status(student_id):
    return jsonify({
        "count": camera_manager.registration_count,
        "total": config.FACE_SAMPLES_PER_PERSON
    })

@app.route('/api/register_cancel/<int:student_id>', methods=['POST'])
def api_register_cancel(student_id):
    camera_manager.stop_registration()
    
    # Xoa sinh vien vua them ra khoi DB
    # pyrefly: ignore [missing-import]
    import mysql.connector
    conn = None
    try:
        from database import get_connection
        conn = get_connection()
        if conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM students WHERE id = %s", (student_id,))
            conn.commit()
            cursor.close()
    except Exception as e:
        print(f"Loi khi xoa student huy dang ky: {e}")
    finally:
        if conn:
            conn.close()

    # Xoa cac file anh mau da chup cua student nay
    if os.path.exists(config.DATASET_DIR):
        for f in os.listdir(config.DATASET_DIR):
            if f.startswith(f"User.{student_id}."):
                try:
                    os.remove(os.path.join(config.DATASET_DIR, f))
                except:
                    pass
                    
    refresh_students_cache()
    return jsonify({"status": "success"})

@app.route('/api/attendance', methods=['GET'])
def api_get_attendance_today():
    records = get_attendance_by_date(date.today())
    for r in records:
        r["attendance_time"] = str(r["attendance_time"])[:8]  # HH:MM:SS
    return jsonify(records)

@app.route('/api/current_processing')
def api_current_processing():
    return jsonify(last_processing_state)

@app.route('/api/camera/resume', methods=['POST'])
def api_camera_resume():
    camera_manager.mode = "recognition"
    camera_manager.current_student_id = None
    last_processing_state["status"] = "no_face"
    last_processing_state["student_name"] = None
    last_processing_state["confidence"] = None
    last_processing_state["steps"] = None
    last_processing_state["last_seen"] = 0
    return jsonify({"status": "success"})

@app.route('/api/train/stats', methods=['GET'])
def api_train_stats():
    students_list = get_all_students()
    num_students = len(students_list)
    
    num_samples = 0
    if os.path.exists(config.DATASET_DIR):
        num_samples = len([f for f in os.listdir(config.DATASET_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
    model_size = None
    last_updated = None
    feat_file = os.path.join(config.MODELS_DIR, "train_features.npy")
    if os.path.exists(feat_file):
        # Tong dung luong ca 5 file model tu cai
        model_files = ["train_features.npy", "train_labels.npy", "label_map.json",
                       "knn_config.json", "threshold.json"]
        size_bytes = sum(
            os.path.getsize(os.path.join(config.MODELS_DIR, f))
            for f in model_files if os.path.exists(os.path.join(config.MODELS_DIR, f)))
        model_size = f"{size_bytes / (1024*1024):.2f} MB"
        mtime = os.path.getmtime(feat_file)
        last_updated = datetime.fromtimestamp(mtime).strftime("%d/%m/%Y %H:%M")
        
    return jsonify({
        "students": num_students,
        "samples": num_samples,
        "model_size": model_size,
        "last_updated": last_updated
    })

@app.route('/api/train', methods=['POST'])
def api_run_train():
    """
    Xay lai 5 file model tu cai (train_features.npy, train_labels.npy,
    label_map.json, knn_config.json, threshold.json) trong models/,
    THAY the cho train LBPH / trainer.yml.
    """
    try:
        build_model_files(config.DATASET_DIR, config.MODELS_DIR,
                          model=config.FEATURE_MODEL, k=config.KNN_K,
                          threshold=config.UNKNOWN_THRESHOLD)
        get_adapter(force_reload=True)   # nap lai bo nhan dien voi model moi
        return jsonify({"status": "success",
                        "message": "Đã trích đặc trưng (LBP+HOG) và cập nhật model nhận dạng (models/) thành công!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/api/history', methods=['GET'])
def api_get_history():
    date_str = request.args.get('date')
    if not date_str:
        return jsonify([])
    try:
        target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        records = get_attendance_by_date(target_date)
        for r in records:
            r["attendance_time"] = str(r["attendance_time"])[:5]
        return jsonify(records)
    except Exception as e:
        print(f"Loi doc lich su: {e}")
        return jsonify([])

@app.route('/api/export/daily')
def api_export_daily():
    date_str = request.args.get('date')
    if not date_str:
        return "Thiếu tham số ngày.", 400
    try:
        target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        file_path = export_daily_attendance(target_date)
        
        if not os.path.isabs(file_path):
            file_path = os.path.abspath(file_path)
            
        return send_file(file_path, as_attachment=True)
    except Exception as e:
        return f"Lỗi xuất báo cáo: {e}", 500

@app.route('/api/export/range')
def api_export_range():
    start_str = request.args.get('start')
    end_str = request.args.get('end')
    if not start_str or not end_str:
        return "Thiếu khoảng ngày.", 400
    try:
        start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
        end_date = datetime.strptime(end_str, "%Y-%m-%d").date()
        file_path = export_range_attendance(start_date, end_date)
        
        if not os.path.isabs(file_path):
            file_path = os.path.abspath(file_path)
            
        return send_file(file_path, as_attachment=True)
    except Exception as e:
        return f"Lỗi xuất báo cáo: {e}", 500

# --- API DÀNH CHO SINH VIÊN CÁ NHÂN ---

@app.route('/api/student/stats', methods=['GET'])
def api_student_stats():
    """Lấy dữ liệu thống kê chuyên cần cho tài khoản sinh viên đang đăng nhập."""
    student_id = session.get('student_id')
    if not student_id:
        return jsonify({"attendance_rate": 0, "present": 0, "absent": 0, "logs": []})
    
    stats = get_student_stats(student_id)
    return jsonify(stats)

@app.route('/api/student/self_checkin', methods=['POST'])
def api_student_self_checkin():
    """API Sinh viên tự chụp webcam và đối chiếu khuôn mặt xác thực để điểm danh."""
    student_id = session.get('student_id')
    if not student_id:
        return jsonify({"status": "error", "message": "Phiên đăng nhập sinh viên không hợp lệ."})
        
    data = request.json
    image_b64 = data.get('image')
    if not image_b64:
        return jsonify({"status": "error", "message": "Không nhận được dữ liệu hình ảnh chụp từ trình duyệt."})
        
    try:
        # Giải mã ảnh base64 gửi từ trình duyệt
        img_data = base64.b64decode(image_b64)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({"status": "error", "message": "Lỗi dữ liệu hình ảnh không hợp lệ."})
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100))
        
        if len(faces) == 0:
            return jsonify({"status": "error", "message": "Không phát hiện thấy khuôn mặt! Vui lòng căn chỉnh lại camera."})
            
        adapter = get_adapter()
        if adapter is None:
            return jsonify({"status": "error", "message": "Hệ thống chưa có cơ sở nhận dạng. Hãy vào trang Huấn luyện để trích đặc trưng."})

        # Lấy khuôn mặt đầu tiên -> pipeline tu cai (LBP+HOG) -> KNN + nguong T
        (x, y, w, h) = faces[0]
        face_crop = preprocess_face(gray, x, y, w, h, target_size=config.FACE_SIZE)
        if face_crop is None or face_crop.size == 0:
            return jsonify({"status": "error", "message": "Lỗi xử lý đặc trưng khuôn mặt."})

        recognized_id, distance, is_known = adapter.predict_face(face_crop)

        # Đối chiếu khuôn mặt có khớp với tài khoản sinh viên đang đăng nhập hay không
        if is_known and recognized_id == student_id:
            accuracy_percent = adapter.calculate_confidence(distance)
            success = mark_attendance(student_id, accuracy_percent)
            if success:
                return jsonify({
                    "status": "success",
                    "message": "Điểm danh xác thực khuôn mặt thành công!",
                    "confidence": accuracy_percent
                })
            else:
                return jsonify({
                    "status": "success",
                    "message": "Hôm nay bạn đã được ghi nhận điểm danh trước đó.",
                    "confidence": accuracy_percent
                })
        else:
            return jsonify({
                "status": "error",
                "message": "Xác thực thất bại! Khuôn mặt trước camera không khớp với tài khoản sinh viên đang đăng nhập."
            })
            
    except Exception as e:
        print(f"Loi tu diem danh: {e}")
        return jsonify({"status": "error", "message": f"Lỗi hệ thống: {str(e)}"})


@app.route('/api/student/self_checkin_server', methods=['POST'])
def api_student_self_checkin_server():
    """API Sinh viên tự điểm danh sử dụng trực tiếp khung hình từ camera máy chủ."""
    student_id = session.get('student_id')
    if not student_id:
        return jsonify({"status": "error", "message": "Phiên đăng nhập sinh viên không hợp lệ."})
        
    try:
        # Lấy khung hình hiện hành từ camera máy chủ
        img = camera_manager.get_frame()
        if img is None:
            return jsonify({"status": "error", "message": "Camera máy chủ chưa hoạt động hoặc bị lỗi."})
            
        # Tiền xử lý và nhận diện giống như tự điểm danh bằng ảnh tải lên
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100))
        
        if len(faces) == 0:
            return jsonify({"status": "error", "message": "Không phát hiện thấy khuôn mặt trước camera máy chủ! Vui lòng căn chỉnh lại tư thế."})
            
        adapter = get_adapter()
        if adapter is None:
            return jsonify({"status": "error", "message": "Hệ thống chưa có cơ sở nhận dạng. Hãy vào trang Huấn luyện để trích đặc trưng."})

        # Lấy khuôn mặt đầu tiên -> pipeline tu cai (LBP+HOG) -> KNN + nguong T
        (x, y, w, h) = faces[0]
        face_crop = preprocess_face(gray, x, y, w, h, target_size=config.FACE_SIZE)
        if face_crop is None or face_crop.size == 0:
            return jsonify({"status": "error", "message": "Lỗi xử lý đặc trưng khuôn mặt."})

        recognized_id, distance, is_known = adapter.predict_face(face_crop)

        # Đối chiếu khuôn mặt có khớp với tài khoản sinh viên đang đăng nhập hay không
        if is_known and recognized_id == student_id:
            accuracy_percent = adapter.calculate_confidence(distance)
            success = mark_attendance(student_id, accuracy_percent)
            if success:
                return jsonify({
                    "status": "success",
                    "message": "Điểm danh xác thực khuôn mặt qua camera máy chủ thành công!",
                    "confidence": accuracy_percent
                })
            else:
                return jsonify({
                    "status": "success",
                    "message": "Hôm nay bạn đã được ghi nhận điểm danh trước đó.",
                    "confidence": accuracy_percent
                })
        else:
            return jsonify({
                "status": "error",
                "message": "Xác thực thất bại! Khuôn mặt trước camera máy chủ không khớp với tài khoản sinh viên đang đăng nhập."
            })
            
    except Exception as e:
        print(f"Loi tu diem danh qua camera may chu: {e}")
        return jsonify({"status": "error", "message": f"Lỗi hệ thống: {str(e)}"})

# --- KHOI DONG HE THONG ---

if __name__ == '__main__':
    # Khoi tao database truoc khi chay
    print("[INFO] Dang kiem tra va khoi tao co so du lieu...")
    init_database()
    
    print("[INFO] Khoi dong server web tai cong 5000...")
    # Chay Flask ở localhost
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
