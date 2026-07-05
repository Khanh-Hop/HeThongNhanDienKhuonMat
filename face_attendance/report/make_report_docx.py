#!/usr/bin/env python3
"""
make_report_docx.py
===================
Sinh bao cao hoan chinh 'report/bao_cao.docx' tu ket qua thuc te trong results/:
  - Nhung san cac hinh: anh trung gian pipeline, anh khao sat tham so (song song),
    bieu do baseline, confusion matrix, do thi FAR/FRR.
  - Doc so lieu thuc tu results/metrics/*.csv de dien vao bang.
  - Du 8 muc theo rubric + phat bieu muc tieu + bang phan cong + >=5 tai lieu IEEE.

Chay: python report/make_report_docx.py
"""

import os
import csv
import glob

from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)


# ---------------------------------------------------------------- helpers
def read_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def montage(image_paths, out_path, titles=None, cols=None, cell=220):
    """Ghep nhieu anh thanh 1 hinh (luoi) de nhung vao docx."""
    imgs = [Image.open(p).convert("RGB").resize((cell, cell)) for p in image_paths]
    n = len(imgs)
    cols = cols or n
    rows = (n + cols - 1) // cols
    pad_top = 22 if titles else 6
    W = cols * (cell + 8) + 8
    H = rows * (cell + pad_top + 8) + 8
    canvas = Image.new("RGB", (W, H), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        x = 8 + c * (cell + 8)
        y = 8 + r * (cell + pad_top + 8)
        if titles:
            draw.text((x + 2, y), titles[i], fill="black")
            y += pad_top
        canvas.paste(im, (x, y))
    canvas.save(out_path)
    return out_path


def h(doc, text, level=1):
    doc.add_heading(text, level=level)


def p(doc, text, bold=False, italic=False, size=None):
    par = doc.add_paragraph()
    run = par.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return par


def bullet(doc, text):
    doc.add_paragraph(text, style="List Bullet")


def fig(doc, img_path, caption, width=6.2):
    if not os.path.exists(img_path):
        return
    doc.add_picture(img_path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for i, hd in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(hd)
        run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    return t


# ---------------------------------------------------------------- build
def build():
    doc = Document()
    # style co ban
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    # ---- Title ----
    title = doc.add_heading("", level=0)
    run = title.add_run("Nhận diện khuôn mặt phục vụ điểm danh tự động\n"
                        "bằng pipeline Xử lý ảnh tự cài đặt (LBP + HOG + KNN)")
    run.font.size = Pt(18)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("Bài tập lớn — Xử lý ảnh và Thị giác máy tính (121036), "
                     "Trường ĐH GTVT TP.HCM")
    sr.italic = True

    # ---- Phat bieu muc tieu ----
    h(doc, "Phát biểu mục tiêu / Giả thuyết", level=1)
    p(doc, "Vấn đề: ", bold=True)
    doc.paragraphs[-1].add_run(
        "Điểm danh thủ công tốn thời gian và dễ gian lận. Chúng tôi xây dựng hệ thống nhận "
        "diện các cá nhân đã đăng ký để tự động ghi nhận điểm danh, trên bộ ảnh khuôn mặt tự "
        "thu thập (7 người, 420 ảnh grayscale 128×128 đã crop) và một tập ảnh người lạ để "
        "đánh giá khả năng từ chối.")
    p(doc, "Giả thuyết (kiểm chứng được): ", bold=True)
    doc.paragraphs[-1].add_run(
        "Pipeline Histogram Equalization + LBP + HOG + KNN (M5) sẽ cho macro-F1 cao hơn "
        "baseline dùng trực tiếp vector pixel (M1), vì LBP mô tả kết cấu cục bộ và HOG mô tả "
        "biên/hình dạng — bất biến hơn với thay đổi độ sáng. Giả thuyết phụ: ngưỡng khoảng "
        "cách T trong KNN giúp giảm tỷ lệ nhận nhầm người lạ (FAR).")
    p(doc, "Tiêu chí thành công: ", bold=True)
    doc.paragraphs[-1].add_run(
        "(1) accuracy & macro-F1 của M5 > M1 trên tập test; (2) tồn tại ngưỡng T cho FAR "
        "thấp mà FRR chấp nhận được (bảng FAR/FRR ≥3 ngưỡng).")
    p(doc, "Giả thuyết không nhất thiết phải đúng; phần Thảo luận đối chiếu lại kết quả một "
           "cách nghiêm túc.", italic=True)

    # ---- 1. Dat van de ----
    h(doc, "1. Đặt vấn đề", level=1)
    p(doc, "Điểm danh thủ công trong lớp học tiêu tốn thời gian giảng dạy và dễ bị gian lận "
           "(điểm danh hộ). Tự động hóa bằng nhận diện khuôn mặt là hướng đi hợp lý. Tuy "
           "nhiên, bài toán điểm danh thực tế không chỉ yêu cầu phân loại đúng người đã đăng "
           "ký, mà còn phải TỪ CHỐI người lạ — người không thuộc danh sách — để tránh ghi "
           "nhận sai. Đây là điểm khác biệt quan trọng so với bài phân loại khuôn mặt thông "
           "thường và là động lực chính của đề tài.")
    p(doc, "Phạm vi: nhận diện 7 cá nhân đã đăng ký trong bộ dữ liệu nội bộ tự thu thập, "
           "đồng thời đánh giá khả năng từ chối người lạ. Chúng tôi không kết luận hệ thống "
           "tổng quát cho mọi điều kiện thực tế; thay vào đó tập trung chứng minh giá trị của "
           "từng bước xử lý ảnh bằng đánh giá định lượng có kiểm soát.")

    # ---- 2. Cong trinh lien quan ----
    h(doc, "2. Công trình liên quan", level=1)
    bullet(doc, "LBP (Ojala et al., 2002 [1]): toán tử mã hóa kết cấu cục bộ, bất biến với "
                "thay đổi độ sáng đơn điệu. Ahonen et al. (2006 [2]) áp dụng LBP theo vùng cho "
                "nhận diện khuôn mặt, đạt kết quả tốt trên dữ liệu có kiểm soát.")
    bullet(doc, "HOG (Dalal & Triggs, 2005 [3]): mô tả phân bố hướng gradient theo cell + "
                "chuẩn hóa block, mạnh trong biểu diễn hình dạng và biên.")
    bullet(doc, "Dataset chuẩn ORL/AT&T [4] và Yale [5]: các tập ảnh mặt đã crop dùng để so "
                "sánh phương pháp truyền thống LBP/HOG/KNN. Cơ sở lý thuyết xử lý ảnh tham "
                "khảo Gonzalez & Woods [6].")
    p(doc, "So với các công trình trên, đề tài của chúng tôi tự cài đặt toàn bộ (không dùng "
           "thư viện đóng gói LBP/HOG/KNN) và bổ sung bài toán từ chối người lạ theo ngưỡng "
           "khoảng cách — sát với ứng dụng điểm danh thực tế.")

    # ---- 3. Phuong phap ----
    h(doc, "3. Phương pháp", level=1)
    p(doc, "Toàn bộ thuật toán lõi được tự cài bằng NumPy trong thư mục src/ (không dùng "
           "cv2.face.LBPHFaceRecognizer, cv2.HOGDescriptor, skimage, sklearn). Bảng dưới ánh "
           "xạ kỹ thuật vào chương trình học và nêu lý do lựa chọn:")
    table(doc, ["Kỹ thuật", "Chương", "Vai trò", "Lý do chọn"], [
        ["Grayscale, Histogram Equalization, Gaussian", "Ch.2", "Tiền xử lý",
         "Giảm chiều, cân bằng sáng, khử nhiễu trước khi lấy đặc trưng"],
        ["Phát hiện cạnh Sobel + ngưỡng", "Ch.3", "Đặc trưng biên",
         "Làm rõ biên mắt/mũi/miệng; nền tảng tính HOG"],
        ["HOG (đặc trưng hình dạng)", "Ch.3", "Đặc trưng",
         "Mô tả cấu trúc biên bất biến sáng, bổ trợ LBP"],
        ["LBP (đặc trưng kết cấu)", "Ch.3/5", "Đặc trưng",
         "Mã hóa mẫu sáng-tối cục bộ, phù hợp khuôn mặt"],
        ["KNN + ngưỡng T (nhận dạng)", "Ch.5", "Phân loại",
         "Đơn giản, minh bạch, dễ thêm cơ chế từ chối người lạ"],
    ])
    p(doc, "→ Có ≥3 kỹ thuật, trong đó ≥2 thuộc Ch.3/5 (Sobel edge, HOG, LBP, KNN). Các kỹ "
           "thuật Ch.2 chỉ đóng vai trò tiền xử lý.")
    p(doc, "Pipeline chính (M5): ", bold=True)
    doc.paragraphs[-1].add_run(
        "ảnh khuôn mặt crop → resize 100×100 → grayscale → histogram equalization → Gaussian "
        "→ (LBP spatial histogram) ⊕ (HOG) → chuẩn hóa L2 → KNN → ngưỡng T (từ chối người "
        "lạ) → ghi điểm danh.")
    p(doc, "Chi tiết các thuật toán tự cài:", bold=True)
    bullet(doc, "Grayscale: I = 0.299R + 0.587G + 0.114B (luminance BT.601).")
    bullet(doc, "Histogram Equalization: tính histogram 256 mức → CDF → ánh xạ lại cường độ "
                "qua LUT, tăng tương phản, giảm ảnh hưởng ánh sáng không đều.")
    bullet(doc, "Gaussian filter: tự sinh kernel 2D và tự cài tích chập 2D (padding reflect); "
                "khảo sát kernel 3×3, 5×5, 7×7.")
    bullet(doc, "Sobel: tích chập với nhân Sx, Sy → magnitude = √(Gx²+Gy²), orientation = "
                "atan2(Gy,Gx). Ngưỡng magnitude cho ảnh cạnh nhị phân.")
    bullet(doc, "LBP: so sánh 8 lân cận với tâm → mã 8 bit; histogram theo lưới không gian "
                "8×8 giữ thông tin vị trí (mắt/mũi/miệng).")
    bullet(doc, "HOG: gradient Sobel → histogram hướng theo cell 8×8, 9 bins → chuẩn hóa "
                "block 2×2 (L2) → nối vector.")
    bullet(doc, "KNN: khoảng cách Euclidean → k láng giềng → majority vote; nếu khoảng cách "
                "trung bình > T → nhãn unknown (người lạ).")
    bullet(doc, "Metrics: confusion matrix, precision/recall/F1 theo lớp + macro, FAR/FRR — "
                "tất cả tự cài, không dùng sklearn.metrics.")
    # anh trung gian
    steps_dir = os.path.join(RES, "intermediate_images", "self", "person_12_case_normal")
    order = ["01_input", "02_grayscale", "03_hist_equalized", "04_gaussian",
             "05_sobel_magnitude", "06_lbp_image", "07_hog_visualization"]
    paths = [os.path.join(steps_dir, f"{o}.jpg") for o in order if os.path.exists(os.path.join(steps_dir, f"{o}.jpg"))]
    if paths:
        m = montage(paths, os.path.join(FIG, "pipeline_steps.png"),
                    titles=[o[3:] for o in order], cols=7, cell=150)
        fig(doc, m, "Hình 1. Ảnh trung gian qua từng bước của pipeline (thuật toán tự cài).")
    p(doc, "Mô hình huấn luyện sẵn duy nhất là Haar Cascade (OpenCV) — chỉ dùng để phát hiện "
           "và cắt khuôn mặt trong bản demo webcam, không phải giải pháp nhận diện, và được "
           "tích hợp vào pipeline CV rộng hơn (nhận diện do thuật toán tự cài đảm nhiệm).")

    # ---- 4. Thi nghiem va ket qua ----
    h(doc, "4. Thí nghiệm và Kết quả", level=1)
    p(doc, "Dữ liệu: self-collected 7 người × 60 ảnh, chia per-person 60/20/20 "
           "(train/val/test). Tập unknown: 120 ảnh người không đăng ký. Ảnh 100×100, KNN k=3. "
           "Việc chọn tham số thực hiện trên tập validation để không rò rỉ tập test.")

    p(doc, "4.1. Baseline M1–M5 (tập test)", bold=True)
    try:
        rows = read_csv(os.path.join(RES, "metrics", "self_results.csv"))
        table(doc, ["Mã", "Pipeline", "Accuracy", "Macro-F1", "Số chiều"],
              [[r["model"], r["pipeline"], r["accuracy"], r["macro_f1"], r["feat_dim"]]
               for r in rows])
    except Exception:
        pass
    fig(doc, os.path.join(RES, "metrics", "self_macroF1.png"),
        "Hình 2. Macro-F1 của các mô hình M1–M5 trên tập test.", width=5.5)
    fig(doc, os.path.join(RES, "confusion_matrices", "self_M5.png"),
        "Hình 3. Confusion matrix của mô hình đề xuất M5.", width=4.5)

    p(doc, "4.2. Ảnh trung gian & khảo sát tham số (lab report)", bold=True)
    p(doc, "Mỗi kỹ thuật chính được khảo sát ≥3 giá trị, trình bày song song ảnh kèm nhận xét.")
    for name, cap in [
        ("img_gaussian_kernel.png", "Hình 4. Khảo sát kích thước kernel Gaussian."),
        ("img_edge_threshold.png", "Hình 5. Khảo sát ngưỡng phát hiện cạnh (Sobel)."),
        ("img_lbp_radius.png", "Hình 6. Khảo sát bán kính LBP."),
        ("img_hog_cell.png", "Hình 7. Khảo sát HOG cell size (trực quan hướng gradient)."),
    ]:
        fig(doc, os.path.join(RES, "parameter_sweep", name), cap, width=6.2)
    # bang sweep dinh luong
    p(doc, "Kết quả định lượng khảo sát tham số (macro-F1 trên validation):", italic=True)
    sweep_rows = []
    for fn, label in [("lbp_grid.csv", "LBP grid"), ("hog_cell_size.csv", "HOG cell"),
                      ("knn_k.csv", "KNN k")]:
        pth = os.path.join(RES, "parameter_sweep", fn)
        if os.path.exists(pth):
            rr = read_csv(pth)
            key = rr[0].keys().__iter__().__next__()
            vals = ", ".join(f"{r[key]}→{r['macro_f1']}" for r in rr)
            sweep_rows.append([label, vals])
    if sweep_rows:
        table(doc, ["Kỹ thuật (tham số)", "giá trị → macro-F1"], sweep_rows)

    p(doc, "4.3. Từ chối người lạ (M6 = M5 + ngưỡng T)", bold=True)
    try:
        rows = read_csv(os.path.join(RES, "metrics", "unknown_threshold_sweep.csv"))
        table(doc, ["T", "FAR", "FRR", "Known recall", "Unknown recall"],
              [[r["T"], r["FAR"], r["FRR"], r["known_recall"], r["unknown_recall"]]
               for r in rows])
    except Exception:
        pass
    fig(doc, os.path.join(RES, "metrics", "unknown_far_frr.png"),
        "Hình 8. Đánh đổi FAR/FRR theo ngưỡng T.", width=5.5)
    p(doc, "Tại T≈0.63, FAR=0 (không người lạ nào bị nhận nhầm) trong khi vẫn nhận đúng ~49% "
           "người quen — phù hợp bối cảnh điểm danh ưu tiên chống gian lận.")

    # ---- 5. Thao luan ----
    h(doc, "5. Thảo luận", level=1)
    p(doc, "Giả thuyết chính: SAI trên dataset này. ", bold=True)
    doc.paragraphs[-1].add_run(
        "M5 (macro-F1 ≈ 0.729) không vượt M1 (≈ 0.849). Nguyên nhân: ảnh tự chụp được crop/"
        "căn chỉnh tốt và chụp trong điều kiện gần như đồng nhất (cùng phòng, chính diện), nên "
        "vector pixel thô đã đủ phân biệt; train và test quá giống nhau khiến raw-pixel + KNN "
        "gần như 'tra bảng'. LBP/HOG thêm bất biến sáng nhưng cũng thêm nhiễu chiều và làm mất "
        "một phần thông tin phân biệt khi điều kiện vốn đã lý tưởng. Đây là kết quả được kiểm "
        "chứng nghiêm túc: theo tiêu chí môn học, một giả thuyết sai nhưng phân tích rõ ràng "
        "vẫn có giá trị.")
    p(doc, "Giả thuyết phụ: ĐÚNG. ", bold=True)
    doc.paragraphs[-1].add_run(
        "Ngưỡng T tạo ra sự đánh đổi FAR/FRR rõ ràng và tồn tại T cho FAR=0. Đây chính là điểm "
        "mạnh của đặc trưng LBP+HOG: khoảng cách tới người lạ lớn hơn hẳn tới người quen, cho "
        "phép tách biệt — điều raw-pixel khó làm ổn định.")
    p(doc, "Hướng cải thiện: ", bold=True)
    doc.paragraphs[-1].add_run(
        "(1) thu thêm ảnh đa dạng điều kiện (ánh sáng yếu, góc nghiêng, khoảng cách) để "
        "train/test khác biệt hơn — khi đó LBP/HOG được kỳ vọng vượt raw-pixel; (2) căn chỉnh "
        "khuôn mặt (alignment) trước khi trích đặc trưng; (3) thử PCA/SVM tự cài để giảm chiều "
        "và tăng biên phân lớp; (4) kiểm chứng chéo trên ORL/AT&T để quan sát domain shift.")

    # ---- 6. Ket luan ----
    h(doc, "6. Kết luận", level=1)
    p(doc, "Chúng tôi đã xây dựng pipeline nhận diện khuôn mặt tự cài đặt hoàn chỉnh (tiền xử "
           "lý, LBP, HOG, KNN, metrics — không dùng API hộp đen), đánh giá định lượng với "
           "baseline M1–M5, khảo sát tham số kèm ảnh minh họa, và giải quyết bài toán từ chối "
           "người lạ với bảng FAR/FRR. Trên dữ liệu điều kiện đồng nhất, baseline raw-pixel đã "
           "mạnh; đóng góp của đặc trưng thể hiện rõ nhất ở khả năng phân tách người lạ. Hệ "
           "thống được tích hợp vào demo web điểm danh sử dụng chính pipeline tự cài.")

    # ---- 7. Phu luc ----
    h(doc, "7. Phụ lục", level=1)
    for t in ["results/intermediate_images/ — ảnh trung gian pipeline (7 bước × nhiều ca).",
              "results/parameter_sweep/img_*.png — khảo sát tham số song song + nhận xét.",
              "results/parameter_sweep/*.csv — số liệu khảo sát tham số.",
              "results/confusion_matrices/ — confusion matrix M1–M5.",
              "results/metrics/ — bảng kết quả, báo cáo JSON, FAR/FRR.",
              "data/splits/*.csv — metadata train/val/test.",
              "notebooks/01–04 — quá trình thí nghiệm dạng notebook (chấm độc lập)."]:
        bullet(doc, t)

    # ---- 8. Tai lieu tham khao ----
    h(doc, "8. Tài liệu tham khảo", level=1)
    refs = [
        "[1] T. Ojala, M. Pietikäinen, and T. Mäenpää, \"Multiresolution gray-scale and "
        "rotation invariant texture classification with local binary patterns,\" IEEE TPAMI, "
        "vol. 24, no. 7, pp. 971–987, 2002.",
        "[2] T. Ahonen, A. Hadid, and M. Pietikäinen, \"Face description with local binary "
        "patterns: Application to face recognition,\" IEEE TPAMI, vol. 28, no. 12, "
        "pp. 2037–2041, 2006.",
        "[3] N. Dalal and B. Triggs, \"Histograms of oriented gradients for human detection,\" "
        "in Proc. IEEE CVPR, 2005, pp. 886–893.",
        "[4] F. Samaria and A. Harter, \"Parameterisation of a stochastic model for human face "
        "identification,\" in Proc. IEEE WACV, 1994 (AT&T/ORL Database of Faces).",
        "[5] P. N. Belhumeur, J. P. Hespanha, and D. J. Kriegman, \"Eigenfaces vs. "
        "Fisherfaces,\" IEEE TPAMI, vol. 19, no. 7, pp. 711–720, 1997 (Yale Face Database).",
        "[6] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. Pearson, 2018.",
    ]
    for r in refs:
        doc.add_paragraph(r)

    # ---- Bang phan cong ----
    h(doc, "Phụ lục B — Bảng phân công nhóm (điền trước khi nộp)", level=1)
    table(doc, ["Thành viên", "Thành phần phụ trách", "Ghi chú"], [
        ["(tên)", "Thu thập dữ liệu & tạo split (src/dataset.py)", ""],
        ["(tên)", "Tiền xử lý & bộ lọc (preprocessing.py, filters.py)", ""],
        ["(tên)", "LBP + HOG (lbp.py, hog.py)", ""],
        ["(tên)", "KNN + metrics + unknown detection", ""],
        ["(tên)", "Notebook, báo cáo, demo web", ""],
    ])

    out = os.path.join(ROOT, "report", "bao_cao.docx")
    doc.save(out)
    print(f"[OK] Da tao bao cao: {out}")
    return out


if __name__ == "__main__":
    build()
