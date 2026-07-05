#!/usr/bin/env python3
"""
run_sweep_images.py
===================
Sinh ANH KHAO SAT THAM SO trinh bay SONG SONG (yeu cau Muc 4 cua rubric:
"chay thu voi it nhat 3 gia tri khac nhau va trinh bay song song ket qua anh
tuong ung, kem nhan xet").

Cac phep khao sat (tren mot khuon mat mau, dung thuat toan TU CAI):
    1. Gaussian filter  : size = [khong loc, 3, 5, 7]     (Ch.2 - tien xu ly)
    2. Edge detection   : nguong = [0.15, 0.30, 0.50]     (Ch.3 - phat hien canh)
    3. LBP radius       : R = [1, 2, 3]                    (Ch.3/5 - dac trung)
    4. HOG cell size    : cell = [4, 8, 16]                (Ch.3 - dac trung)

Dau ra: results/parameter_sweep/img_<ten>.png  (kem nhan xet duoi hinh).
"""

import os
import numpy as np

from src import dataset as ds
from src import filters
from src import lbp as lbp_mod
from src import hog as hog_mod
from src import preprocessing as pp
from src import visualization as viz

OUT = os.path.join("results", "parameter_sweep")


def _sample_face(data_dir, size=(128, 128)):
    """Lay mot khuon mat mau (anh dau tien theo thu tu) da can bang sang."""
    f = ds.list_images(data_dir)[0]
    gray = ds.load_gray(f, size)
    return pp.hist_equalize(gray)


def run(data_dir="face_attendance/dataset"):
    os.makedirs(OUT, exist_ok=True)
    face = _sample_face(data_dir)
    print(f"[INFO] Khao sat anh tren khuon mat mau ({face.shape}).")

    # 1. Gaussian filter size
    sizes = [1, 3, 5, 7]
    imgs = [filters.gaussian_blur(face, size=s) for s in sizes]
    titles = ["Khong loc" if s == 1 else f"{s}x{s}" for s in sizes]
    viz.plot_image_sweep(
        imgs, titles, "Khao sat Gaussian filter (kich thuoc kernel)",
        os.path.join(OUT, "img_gaussian_kernel.png"),
        comment="Kernel cang lon anh cang mượt (giam nhieu) nhung mat chi tiet "
                "bien; 5x5 can bang tot giua khu nhieu va giu net.")

    # 2. Edge detection threshold (Ch.3)
    thrs = [0.15, 0.30, 0.50]
    imgs = [filters.edge_map(face, threshold=t) for t in thrs]
    titles = [f"T={t}" for t in thrs]
    viz.plot_image_sweep(
        imgs, titles, "Khao sat phat hien canh (nguong magnitude Sobel)",
        os.path.join(OUT, "img_edge_threshold.png"),
        comment="Nguong thap giu nhieu canh (ke ca nhieu nen); nguong cao chi giu "
                "canh manh (vien mat, mui, mieng) nhung de dut net.")

    # 3. LBP radius (Ch.3/5)
    radii = [1, 2, 3]
    imgs = []
    for r in radii:
        if r == 1:
            imgs.append(lbp_mod.lbp_image(face))
        else:
            imgs.append(lbp_mod._lbp_image_radius(face, r))
    titles = [f"R={r}" for r in radii]
    viz.plot_image_sweep(
        imgs, titles, "Khao sat LBP ban kinh lay mau lan can",
        os.path.join(OUT, "img_lbp_radius.png"),
        comment="R nho ma hoa ket cau min (chi tiet cuc bo); R lon bao quat vung "
                "rong hon, on dinh voi nhieu nhung giam chi tiet.")

    # 4. HOG cell size (Ch.3)
    cells = [4, 8, 16]
    blurred = filters.gaussian_blur(face, size=5)
    imgs = [hog_mod.hog_visualization(blurred, cell_size=c, bins=9) for c in cells]
    titles = [f"cell {c}x{c}" for c in cells]
    viz.plot_image_sweep(
        imgs, titles, "Khao sat HOG cell size (truc quan huong gradient)",
        os.path.join(OUT, "img_hog_cell.png"),
        comment="Cell nho -> nhieu o, mo ta chi tiet nhung vector dai & de nhieu; "
                "cell lon -> tho hon, vector ngan, on dinh hon.")

    print(f"[OK] Da luu 4 anh khao sat song song trong {OUT}/ (img_*.png)")


if __name__ == "__main__":
    run()
