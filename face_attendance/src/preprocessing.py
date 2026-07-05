"""
preprocessing.py
================
Cac buoc tien xu ly anh TU CAI DAT bang NumPy.

Buoc trong pipeline:
    1. rgb_to_gray        : chuyen RGB -> grayscale theo cong thuc luminance
    2. resize_nn          : chuan hoa kich thuoc (nearest-neighbor tu cai)
    3. hist_equalize      : can bang histogram (tang tuong phan)
    4. minmax_normalize   : chuan hoa vector dac trung ve [0, 1]
    5. l2_normalize       : chuan hoa vector theo chuan L2

Khong dung cv2.cvtColor / cv2.equalizeHist / cv2.resize trong phan thuat toan chinh.
"""

import numpy as np


def rgb_to_gray(img_rgb):
    """
    Chuyen anh mau RGB (H x W x 3, gia tri 0-255) sang anh xam.

    Cong thuc luminance chuan (ITU-R BT.601):
        I = 0.299 R + 0.587 G + 0.114 B

    Neu dau vao da la anh xam 2D thi tra ve nguyen ve (uint8).
    """
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        return arr.astype(np.uint8)
    if arr.shape[2] == 4:  # bo kenh alpha neu co
        arr = arr[..., :3]
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def resize_nn(gray, size):
    """
    Resize anh xam ve kich thuoc (H_out, W_out) bang nearest-neighbor.
    Tu cai bang cach anh xa chi so, khong dung cv2.resize.

    size: tuple (height, width)
    """
    gray = np.asarray(gray)
    h_in, w_in = gray.shape[:2]
    h_out, w_out = size
    # Chi so hang/cot goc tuong ung voi tung pixel dau ra
    row_idx = (np.arange(h_out) * (h_in / h_out)).astype(np.int64)
    col_idx = (np.arange(w_out) * (w_in / w_out)).astype(np.int64)
    row_idx = np.clip(row_idx, 0, h_in - 1)
    col_idx = np.clip(col_idx, 0, w_in - 1)
    return gray[np.ix_(row_idx, col_idx)]


def compute_histogram(gray, bins=256):
    """Tinh histogram 256 muc xam cua anh (dung np.bincount)."""
    gray = np.asarray(gray).astype(np.int64).ravel()
    return np.bincount(gray, minlength=bins)[:bins]


def hist_equalize(gray):
    """
    Histogram Equalization TU CAI:
        1. Tinh histogram 256 muc xam
        2. Tinh ham phan phoi tich luy CDF
        3. Anh xa lai cuong do pixel qua bang tra cuu (LUT)

    Tang tuong phan, giam anh huong cua anh sang khong dong deu.
    """
    gray = np.asarray(gray).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:  # anh toan mot mau
        return gray.copy()
    cdf_min = nonzero[0]
    total = gray.size
    if total - cdf_min == 0:
        return gray.copy()
    lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]


def minmax_normalize(vec, eps=1e-8):
    """Chuan hoa vector/mang ve [0, 1] theo min-max."""
    vec = np.asarray(vec, dtype=np.float64)
    vmin, vmax = vec.min(), vec.max()
    return (vec - vmin) / (vmax - vmin + eps)


def l2_normalize(vec, eps=1e-8):
    """Chuan hoa vector theo chuan L2 (dung khi noi LBP + HOG)."""
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.sqrt((vec ** 2).sum())
    return vec / (norm + eps)


def to_float_vector(gray):
    """Duoi anh 2D thanh vector 1D kieu float (dac trung Raw Pixel cho M1/M2)."""
    return np.asarray(gray, dtype=np.float64).ravel()
