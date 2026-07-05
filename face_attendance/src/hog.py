"""
hog.py
======
Histogram of Oriented Gradients (HOG) TU CAI DAT bang NumPy.

Quy trinh:
    1. Tinh Gx, Gy, magnitude, orientation bang Sobel tu cai (src/filters.py)
    2. Quy huong ve [0, 180) - unsigned gradient
    3. Chia anh thanh cac cell (cell_size x cell_size)
    4. Voi moi pixel, cong magnitude vao bin huong tuong ung (co noi suy mem)
    5. Chuan hoa theo block 2x2 cell bang chuan L2
    6. Noi toan bo block thanh mot vector

HOG mo ta hinh dang tong the va bien dac trung tren khuon mat.
Khong dung cv2.HOGDescriptor hay skimage.feature.hog.
"""

import numpy as np
from . import filters


def _cell_histograms(mag, ori_deg, cell_size, bins):
    """
    Gom histogram huong gradient cho tung cell.
    Tra ve mang (n_cells_y, n_cells_x, bins).
    """
    h, w = mag.shape
    n_cy = h // cell_size
    n_cx = w // cell_size
    bin_width = 180.0 / bins
    cell_hist = np.zeros((n_cy, n_cx, bins), dtype=np.float64)

    for cy in range(n_cy):
        for cx in range(n_cx):
            y0, x0 = cy * cell_size, cx * cell_size
            m = mag[y0:y0 + cell_size, x0:x0 + cell_size].ravel()
            o = ori_deg[y0:y0 + cell_size, x0:x0 + cell_size].ravel()
            # Noi suy mem giua 2 bin ke nhau (tri-linear rut gon theo goc)
            b = o / bin_width - 0.5
            b0 = np.floor(b).astype(int)
            frac = b - b0
            b0_mod = b0 % bins
            b1_mod = (b0 + 1) % bins
            hist = np.zeros(bins, dtype=np.float64)
            np.add.at(hist, b0_mod, m * (1 - frac))
            np.add.at(hist, b1_mod, m * frac)
            cell_hist[cy, cx] = hist
    return cell_hist


def hog_descriptor(gray, cell_size=8, bins=9, block=2, eps=1e-8):
    """
    Vector dac trung HOG cua anh xam.

    cell_size : kich thuoc o (pixel)
    bins      : so bin huong (unsigned, 0-180)
    block     : so cell moi chieu trong 1 block (chuan hoa L2)
    """
    gray = np.asarray(gray, dtype=np.float64)
    _, _, mag, ori = filters.sobel_gradients(gray)
    # Quy huong ve [0, 180): unsigned gradient
    ori_deg = (np.degrees(ori) % 180.0)

    cell_hist = _cell_histograms(mag, ori_deg, cell_size, bins)
    n_cy, n_cx, _ = cell_hist.shape

    features = []
    for by in range(n_cy - block + 1):
        for bx in range(n_cx - block + 1):
            blk = cell_hist[by:by + block, bx:bx + block, :].ravel()
            norm = np.sqrt((blk ** 2).sum() + eps ** 2)
            features.append(blk / norm)
    if not features:  # anh qua nho so voi block
        return cell_hist.ravel()
    return np.concatenate(features)


def hog_visualization(gray, cell_size=8, bins=9):
    """
    Sinh anh minh hoa huong gradient theo cell (de xuat phu luc anh trung gian).
    Tra ve anh float [0,1]: moi cell ve cac nan hoa theo cuong do tung bin.
    """
    gray = np.asarray(gray, dtype=np.float64)
    _, _, mag, ori = filters.sobel_gradients(gray)
    ori_deg = (np.degrees(ori) % 180.0)
    cell_hist = _cell_histograms(mag, ori_deg, cell_size, bins)
    n_cy, n_cx, _ = cell_hist.shape

    vis = np.zeros((n_cy * cell_size, n_cx * cell_size), dtype=np.float64)
    half = cell_size / 2.0
    max_val = cell_hist.max() + 1e-8
    for cy in range(n_cy):
        for cx in range(n_cx):
            cyc = int(cy * cell_size + half)
            cxc = int(cx * cell_size + half)
            for b in range(bins):
                angle = np.deg2rad(b * 180.0 / bins)
                strength = cell_hist[cy, cx, b] / max_val
                dy = int(np.sin(angle) * half * strength)
                dx = int(np.cos(angle) * half * strength)
                y0, y1 = np.clip([cyc - dy, cyc + dy], 0, vis.shape[0] - 1)
                x0, x1 = np.clip([cxc - dx, cxc + dx], 0, vis.shape[1] - 1)
                # Ve duong thang don gian bang noi suy tuyen tinh
                npix = max(abs(y1 - y0), abs(x1 - x0), 1)
                ys = np.linspace(y0, y1, npix).astype(int)
                xs = np.linspace(x0, x1, npix).astype(int)
                vis[ys, xs] = np.maximum(vis[ys, xs], strength)
    return vis
