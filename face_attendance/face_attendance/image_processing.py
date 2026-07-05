import cv2
import numpy as np
import base64

def compute_lbp_fast(img):
    """
    Tính toán nhanh ảnh đặc trưng LBP (Local Binary Pattern) bằng Numpy vectorization.
    """
    if len(img.shape) > 2:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    
    # Ma trận trung tâm (bỏ viền 1 pixel)
    center = img[1:-1, 1:-1]
    
    # So sánh với 8 pixel lân cận và dịch bit tương ứng
    lbp |= ((img[0:-2, 0:-2] >= center).astype(np.uint8) << 7)  # Top-Left
    lbp |= ((img[0:-2, 1:-1] >= center).astype(np.uint8) << 6)  # Top
    lbp |= ((img[0:-2, 2:]   >= center).astype(np.uint8) << 5)  # Top-Right
    lbp |= ((img[1:-1, 2:]   >= center).astype(np.uint8) << 4)  # Right
    lbp |= ((img[2:,   2:]   >= center).astype(np.uint8) << 3)  # Bottom-Right
    lbp |= ((img[2:,   1:-1] >= center).astype(np.uint8) << 2)  # Bottom
    lbp |= ((img[2:,   0:-2] >= center).astype(np.uint8) << 1)  # Bottom-Left
    lbp |= ((img[1:-1, 0:-2] >= center).astype(np.uint8) << 0)  # Left
    
    # Padding viền để giữ nguyên kích thước gốc
    return cv2.copyMakeBorder(lbp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)

def preprocess_face(gray_img, x, y, w, h, target_size=(128, 128)):
    """
    Tiền xử lý ảnh khuôn mặt để nâng cao chất lượng nhận diện:
    1. Cắt vùng khuôn mặt (Crop)
    2. Cân bằng tương phản thích ứng (CLAHE)
    3. Lọc nhiễu bảo toàn cạnh (Bilateral Filter)
    4. Resize về kích thước chuẩn
    """
    # 1. Cắt ảnh khuôn mặt
    face_crop = gray_img[y:y+h, x:x+w]
    
    if face_crop.size == 0:
        return None

    # 2. Cân bằng độ sáng thích ứng CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    face_clahe = clahe.apply(face_crop)
    
    # 3. Lọc nhiễu bảo toàn biên cạnh (Bilateral Filter)
    face_filtered = cv2.bilateralFilter(face_clahe, 9, 75, 75)
    
    # 4. Chuẩn hóa kích thước
    face_resized = cv2.resize(face_filtered, target_size, interpolation=cv2.INTER_AREA)
    
    return face_resized

def encode_img_to_base64(img):
    """Mã hóa ảnh OpenCV sang chuỗi Base64 để truyền lên Web UI."""
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')

def get_processing_steps(bgr_frame, x, y, w, h, target_size=(128, 128)):
    """
    Chạy qua toàn bộ luồng tiền xử lý ảnh và trả về ảnh của từng bước
    được mã hóa Base64 để hiển thị trực quan lên giao diện Web.
    """
    face_bgr = bgr_frame[y:y+h, x:x+w]
    if face_bgr.size == 0:
        return None
        
    face_bgr_resized = cv2.resize(face_bgr, target_size, interpolation=cv2.INTER_AREA)
    gray_img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    
    # Bước 1: Ảnh xám gốc (Grayscale)
    step1_gray = cv2.resize(gray_img, target_size, interpolation=cv2.INTER_AREA)
    
    # Bước 2: Cân bằng CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    step2_clahe = clahe.apply(step1_gray)
    
    # Bước 3: Lọc nhiễu Bilateral
    step3_filtered = cv2.bilateralFilter(step2_clahe, 9, 75, 75)
    
    # Bước 4: Ảnh đặc trưng LBP
    step4_lbp = compute_lbp_fast(step3_filtered)
    
    return {
        "original": encode_img_to_base64(face_bgr_resized),
        "grayscale": encode_img_to_base64(step1_gray),
        "clahe": encode_img_to_base64(step2_clahe),
        "bilateral": encode_img_to_base64(step3_filtered),
        "lbp": encode_img_to_base64(step4_lbp)
    }

def segment_skin(bgr_img, s_min=30):
    """
    Phan doan mau da nguoi trong khong gian mau HSV (Chuyen de Chuong 4).
    Tra ve mat na nhi phan (Binary Mask) cua vung da.
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    
    # Khoang mau da nguoi tieu chuan trong HSV
    lower_skin1 = np.array([0, s_min, 60], dtype=np.uint8)
    upper_skin1 = np.array([20, 150, 255], dtype=np.uint8)
    
    lower_skin2 = np.array([170, s_min, 60], dtype=np.uint8)
    upper_skin2 = np.array([180, 150, 255], dtype=np.uint8)
    
    mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
    mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
    
    mask = cv2.bitwise_or(mask1, mask2)
    
    # Dung phep mo hinh hoc (Morphological Opening) de loc nhieu dom nho
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    return mask

def sweep_skin(bgr_img):
    """Khao sat tham so cho Phan doan mau da HSV (S_min = 15, 30, 60)"""
    import time
    values = [15, 30, 60]
    results = {}
    stats = {}
    for val in values:
        t_start = time.time()
        mask = segment_skin(bgr_img, s_min=val)
        duration_ms = round((time.time() - t_start) * 1000, 1)
        
        # Tinh toan ty le vung da trong anh
        skin_pixels = int(np.sum(mask > 0))
        total_pixels = mask.size
        skin_ratio = round((skin_pixels / total_pixels) * 100, 1)
        
        results[str(val)] = encode_img_to_base64(mask)
        stats[str(val)] = {
            "time_ms": duration_ms,
            "skin_ratio": skin_ratio
        }
        
    comment = (
        "• <b>S_min = 15:</b> Ngưỡng S thấp nên phân đoạn nhận diện cả các vùng có sắc độ gần giống da "
        "(như màu gỗ sàn, bàn học màu vàng nhạt). Nhiều nhiễu nền (False Positives).<br>"
        "• <b>S_min = 30:</b> Ngưỡng S tối ưu, phân đoạn sạch sẽ các vùng da mặt và cổ của sinh viên, "
        "triệt tiêu hầu hết nhiễu nền phía sau.<br>"
        "• <b>S_min = 60:</b> Ngưỡng S quá cao làm mất nhiều vùng da thật bị khuất sáng hoặc vùng da có "
        "độ bão hòa màu thấp (như trán, má dưới ánh sáng trắng). Bị đứt gãy phân đoạn."
    )
    return results, stats, comment

def sweep_haar(bgr_img):
    """Khao sat tham so cho Phat hien mat Haar Cascade (minNeighbors = 2, 4, 8)"""
    import time
    import config
    values = [2, 4, 8]
    results = {}
    stats = {}
    face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    
    for val in values:
        t_start = time.time()
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=val, minSize=(40, 40))
        duration_ms = round((time.time() - t_start) * 1000, 1)
        
        temp_img = bgr_img.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(temp_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
        results[str(val)] = encode_img_to_base64(temp_img)
        stats[str(val)] = {
            "time_ms": duration_ms,
            "detected_count": len(faces)
        }
        
    comment = (
        "• <b>minNeighbors = 2:</b> Độ nhạy cực cao, phát hiện khuôn mặt rất nhanh kể cả ở xa. Tuy nhiên, "
        "xuất hiện nhiều hộp nhận diện sai (False Positives) ở các vùng hoa văn nền.<br>"
        "• <b>minNeighbors = 4:</b> Ngưỡng cân bằng tốt nhất cho hệ thống thời gian thực. Phát hiện chính xác "
        "khuôn mặt sinh viên, triệt tiêu hầu hết các phát hiện nhầm nền phòng học.<br>"
        "• <b>minNeighbors = 8:</b> Độ chặt chẽ rất cao, hoàn toàn không có phát hiện sai. Tuy nhiên, hệ thống "
        "bị giảm độ nhạy đáng kể, dễ bỏ sót các khuôn mặt ở xa camera hoặc khi mặt nghiêng nhẹ."
    )
    return results, stats, comment

def sweep_bilateral(bgr_img):
    """Khao sat tham so cho Bo loc Bilateral Filter (d = 3, 9, 15) tren khuon mat"""
    import time
    import config
    values = [3, 9, 15]
    results = {}
    stats = {}
    
    # Lay khuon mat de loc cho ro rang
    face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100))
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        face_crop = gray[y:y+h, x:x+w]
    else:
        # Crop giua anh neu khong tim thay mat
        h_i, w_i, _ = bgr_img.shape
        sz = min(h_i, w_i, 200)
        face_crop = gray[(h_i-sz)//2 : (h_i+sz)//2, (w_i-sz)//2 : (w_i+sz)//2]
        
    face_crop = cv2.resize(face_crop, (150, 150), interpolation=cv2.INTER_AREA)
    
    # Chay CLAHE truoc de lam noi bat chi tiet
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    face_clahe = clahe.apply(face_crop)
    
    for val in values:
        t_start = time.time()
        filtered = cv2.bilateralFilter(face_clahe, val, 75, 75)
        duration_ms = round((time.time() - t_start) * 1000, 2)
        
        results[str(val)] = encode_img_to_base64(filtered)
        stats[str(val)] = {
            "time_ms": duration_ms
        }
        
    comment = (
        "• <b>d = 3:</b> Kích thước hạt lọc nhỏ (3x3), thời gian xử lý cực nhanh nhưng hiệu quả khử nhiễu camera thấp. "
        "Ảnh khuôn mặt còn nhiều hạt hạt sần nhỏ.<br>"
        "• <b>d = 9:</b> Kích thước tối ưu (9x9), khử sạch hoàn toàn nhiễu hạt bề mặt da mặt của sinh viên trong khi "
        "vẫn giữ nguyên độ sắc nét của các đường biên mắt, mũi, miệng.<br>"
        "• <b>d = 15:</b> Kích thước lớn (15x15) làm tăng thời gian xử lý lên đáng kể. Bề mặt da bị làm mịn quá mức "
        "(nhìn giả) và một số biên cạnh nhỏ bắt đầu bị mờ nhẹ."
    )
    return results, stats, comment

def sweep_lbp(bgr_img):
    """Khao sat tham so cho Luoi dac trung LBPH (Lưới 4x4, 8x8, 12x12)"""
    import time
    import config
    values = [4, 8, 12]
    results = {}
    stats = {}
    
    face_detector = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(100, 100))
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        face_crop = gray[y:y+h, x:x+w]
    else:
        h_i, w_i, _ = bgr_img.shape
        sz = min(h_i, w_i, 200)
        face_crop = gray[(h_i-sz)//2 : (h_i+sz)//2, (w_i-sz)//2 : (w_i+sz)//2]
        
    face_crop = cv2.resize(face_crop, (150, 150), interpolation=cv2.INTER_AREA)
    
    # Preprocess
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    face_clahe = clahe.apply(face_crop)
    face_filtered = cv2.bilateralFilter(face_clahe, 9, 75, 75)
    lbp = compute_lbp_fast(face_filtered)
    
    for val in values:
        t_start = time.time()
        # Ve overlay luoi o len anh LBP
        temp_lbp = cv2.cvtColor(lbp, cv2.COLOR_GRAY2BGR)
        h_c, w_c, _ = temp_lbp.shape
        
        # Ke doc va ngang
        for i in range(1, val):
            cx = int(w_c * i / val)
            cv2.line(temp_lbp, (cx, 0), (cx, h_c), (0, 165, 255), 1)  # Grid doc
            cy = int(h_c * i / val)
            cv2.line(temp_lbp, (0, cy), (w_c, cy), (0, 165, 255), 1)  # Grid ngang
            
        duration_ms = round((time.time() - t_start) * 1000, 2)
        results[f"{val}x{val}"] = encode_img_to_base64(temp_lbp)
        stats[f"{val}x{val}"] = {
            "time_ms": duration_ms,
            "num_cells": val * val
        }
        
    comment = (
        "• <b>Lưới 4x4 (16 ô):</b> Chia lưới quá thô. Mỗi vùng quá rộng nên lược đồ histogram bị mất các đặc trưng "
        "cục bộ chi tiết, làm giảm độ chính xác nhận dạng đối chiếu.<br>"
        "• <b>Lưới 8x8 (64 ô):</b> Cấu hình lưới tối ưu nhất của hệ thống. Đạt sự cân bằng tuyệt vời giữa việc giữ chi "
        "tiết đặc trưng cục bộ (mắt, mũi, khóe miệng) và kích thước vector đặc trưng tổng thể.<br>"
        "• <b>Lưới 12x12 (144 ô):</b> Chia lưới quá mịn. Lượng đặc trưng quá nhiều làm tăng kích thước file model và "
        "thời gian so sánh histogram Chi-Square, dễ dẫn đến hiện tượng quá khớp (Overfitting)."
    )
    return results, stats, comment
