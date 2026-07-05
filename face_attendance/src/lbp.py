"""
lbp.py
======
Local Binary Pattern (LBP) TU CAI DAT bang NumPy.

LBP ma hoa ket cau cuc bo: so sanh moi pixel trung tam voi 8 lan can, tao
ma 8 bit. Sau do tinh histogram LBP (co the chia luoi khong gian) lam vector
dac trung. Rat phu hop voi khuon mat vi vung mat/mui/mieng tao ra cac mau
sang-toi cuc bo dac trung.

Khong dung skimage.feature.local_binary_pattern.
"""

import numpy as np

# Thu tu 8 lan can, bit cao nhat (<<7) o Top-Left, di theo chieu kim dong ho.
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
            (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_image(gray):
    """
    Tinh anh LBP co ban 8 lan can (ban kinh R=1).

    Voi moi pixel (khong tinh vien 1px), so sanh 8 lan can >= trung tam thi
    dat bit = 1. Ket qua la anh ma LBP kich thuoc (H-2) x (W-2), gia tri 0-255.

    Cai dat vector hoa (khong vong lap tren tung pixel).
    """
    gray = np.asarray(gray, dtype=np.int16)
    center = gray[1:-1, 1:-1]
    code = np.zeros(center.shape, dtype=np.uint8)
    for i, (dy, dx) in enumerate(_OFFSETS):
        # Cua so lan can tuong ung voi dich chuyen (dy, dx)
        neigh = gray[1 + dy:gray.shape[0] - 1 + dy,
                     1 + dx:gray.shape[1] - 1 + dx]
        bit = (neigh >= center).astype(np.uint8)
        code |= bit << (7 - i)
    return code


def _lbp_image_radius(gray, radius):
    """
    LBP 8 diem tren duong tron ban kinh 'radius' (dung cho khao sat tham so).
    Lay mau lan can bang lam tron toa do (nearest-neighbor) de tranh phu thuoc
    thu vien noi suy ben ngoai.
    """
    gray = np.asarray(gray, dtype=np.float64)
    h, w = gray.shape
    angles = np.arange(8) * (2 * np.pi / 8)
    # Bit cao nhat o goc 0; theo quy uoc LBP tron
    out = np.zeros((h - 2 * radius, w - 2 * radius), dtype=np.uint8)
    center = gray[radius:h - radius, radius:w - radius]
    for i, a in enumerate(angles):
        dy = int(round(-radius * np.sin(a)))
        dx = int(round(radius * np.cos(a)))
        neigh = gray[radius + dy:h - radius + dy,
                     radius + dx:w - radius + dx]
        bit = (neigh >= center).astype(np.uint8)
        out |= bit << (7 - i)
    return out


def lbp_histogram(lbp, bins=256, normalize=True):
    """Histogram cua anh LBP (256 bins). Chuan hoa thanh phan bo xac suat."""
    hist = np.bincount(np.asarray(lbp).ravel(), minlength=bins)[:bins].astype(np.float64)
    if normalize:
        hist = hist / (hist.sum() + 1e-8)
    return hist


def spatial_lbp_histogram(gray, grid=(8, 8), radius=1, normalize=True):
    """
    Vector dac trung LBP khong gian: chia anh LBP thanh luoi grid[0] x grid[1]
    o, tinh histogram LBP tren tung o roi noi lai. Cach nay giu thong tin vi
    tri (mat o dau, mui o giua...) thay vi mot histogram toan cuc.

    Day la dac trung LBP dung cho M3 va M5.
    """
    if radius == 1:
        lbp = lbp_image(gray)
    else:
        lbp = _lbp_image_radius(gray, radius)

    gh, gw = grid
    h, w = lbp.shape
    cell_h = h // gh
    cell_w = w // gw
    features = []
    for r in range(gh):
        for c in range(gw):
            y0 = r * cell_h
            x0 = c * cell_w
            # O cuoi lay het phan du de khong bo sot pixel
            y1 = h if r == gh - 1 else y0 + cell_h
            x1 = w if c == gw - 1 else x0 + cell_w
            block = lbp[y0:y1, x0:x1]
            features.append(lbp_histogram(block, bins=256, normalize=normalize))
    return np.concatenate(features)
