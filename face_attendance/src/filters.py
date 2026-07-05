"""
filters.py
==========
Bo loc khong gian TU CAI DAT bang NumPy.

    - gaussian_kernel : sinh nhan Gaussian 2D
    - convolve2d      : tich chap 2D tu cai (padding 'reflect')
    - gaussian_blur   : lam mượt anh bang Gaussian
    - sobel_gradients : tinh Gx, Gy, magnitude, orientation

Khong dung cv2.filter2D / cv2.GaussianBlur / cv2.Sobel trong phan thuat toan chinh.
"""

import numpy as np


def gaussian_kernel(size, sigma=None):
    """
    Sinh nhan Gaussian 2D kich thuoc (size x size), da chuan hoa tong = 1.
    Neu sigma khong truyen, uoc luong sigma = size / 6.
    """
    if size % 2 == 0:
        raise ValueError("Kich thuoc kernel phai la so le (3, 5, 7, ...).")
    if sigma is None:
        sigma = size / 6.0
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def convolve2d(gray, kernel):
    """
    Tich chap 2D TU CAI (thuc chat la correlation; kernel Gaussian/Sobel
    doi xung nen tuong duong). Padding kieu 'reflect' de giu kich thuoc.

    Cai dat vector hoa: truot cua so bang cach cong don cac ban dich chuyen
    cua anh da padding, tranh vong lap Python tren tung pixel -> nhanh hon.
    """
    gray = np.asarray(gray, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(gray, ((ph, ph), (pw, pw)), mode="reflect")
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def gaussian_blur(gray, size=5, sigma=None):
    """Lam mượt anh bang Gaussian filter tu cai. Tra ve uint8."""
    if size <= 1:  # 'khong loc'
        return np.asarray(gray, dtype=np.uint8)
    kernel = gaussian_kernel(size, sigma)
    blurred = convolve2d(gray, kernel)
    return np.clip(blurred, 0, 255).astype(np.uint8)


# --- Nhan Sobel chuan ---
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)

SOBEL_Y = np.array([[1, 2, 1],
                    [0, 0, 0],
                    [-1, -2, -1]], dtype=np.float64)


def sobel_gradients(gray):
    """
    Tinh gradient bang Sobel TU CAI.

    Tra ve:
        gx  : dao ham theo phuong ngang
        gy  : dao ham theo phuong doc
        mag : do lon gradient = sqrt(gx^2 + gy^2)
        ori : huong gradient (radian) = atan2(gy, gx)
    """
    gray = np.asarray(gray, dtype=np.float64)
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ori = np.arctan2(gy, gx)
    return gx, gy, mag, ori


def edge_map(gray, threshold=0.3, blur_size=3):
    """
    PHAT HIEN CANH (Chuong 3) TU CAI dua tren do lon gradient Sobel.

    Buoc:
        1. Lam mượt nhe bang Gaussian (giam nhieu truoc khi lay dao ham)
        2. Tinh magnitude Sobel, chuan hoa ve [0, 1]
        3. Nguong hoa: pixel co magnitude > threshold -> canh (255)

    'threshold' la tham so quan trong duoc KHAO SAT (parameter sweep): nguong
    thap giu nhieu canh (ke ca nhieu), nguong cao chi giu canh manh.
    Tra ve anh nhi phan canh (uint8, 0/255).
    """
    if blur_size and blur_size > 1:
        gray = gaussian_blur(gray, size=blur_size)
    _, _, mag, _ = sobel_gradients(gray)
    mag_norm = mag / (mag.max() + 1e-8)
    edges = (mag_norm > threshold).astype(np.uint8) * 255
    return edges
