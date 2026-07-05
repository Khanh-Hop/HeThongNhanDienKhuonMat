"""
features.py
===========
Ghep cac buoc tu cai (preprocessing + LBP + HOG) thanh cac PIPELINE dac trung
tuong ung voi tung mo hinh baseline M1..M5 trong ke hoach.

    M1: Resize -> Gray -> Raw Pixel
    M2: Resize -> Gray -> Histogram Equalization -> Raw Pixel
    M3: Gray -> HE -> LBP histogram (khong gian)
    M4: Gray -> Gaussian -> Sobel -> HOG
    M5: Gray -> HE -> Gaussian -> (LBP + HOG) noi & chuan hoa   [de xuat chinh]

Moi ham nhan anh xam da resize (do dataset.load_gray dam nhiem) va tra ve
vector dac trung 1D. Tham so mac dinh co the ghi de khi khao sat tham so.
"""

import numpy as np

from . import preprocessing as pp
from . import filters
from . import lbp as lbp_mod
from . import hog as hog_mod


# --------- Cau hinh mac dinh cua pipeline (co the override khi sweep) ---------
DEFAULT_PARAMS = {
    "gauss_size": 5,      # kich thuoc Gaussian kernel (1 = khong loc)
    "lbp_grid": (8, 8),   # luoi khong gian LBP
    "lbp_radius": 1,
    "hog_cell": 8,        # cell size HOG
    "hog_bins": 9,
}


def _params(overrides):
    p = dict(DEFAULT_PARAMS)
    if overrides:
        p.update(overrides)
    return p


def feat_m1(gray, params=None):
    """M1 - Raw Pixel."""
    return pp.minmax_normalize(pp.to_float_vector(gray))


def feat_m2(gray, params=None):
    """M2 - Histogram Equalization + Raw Pixel."""
    eq = pp.hist_equalize(gray)
    return pp.minmax_normalize(pp.to_float_vector(eq))


def feat_m3(gray, params=None):
    """M3 - HE + LBP histogram khong gian."""
    p = _params(params)
    eq = pp.hist_equalize(gray)
    return lbp_mod.spatial_lbp_histogram(eq, grid=p["lbp_grid"], radius=p["lbp_radius"])


def feat_m4(gray, params=None):
    """M4 - Gaussian + Sobel + HOG."""
    p = _params(params)
    blurred = filters.gaussian_blur(gray, size=p["gauss_size"])
    return hog_mod.hog_descriptor(blurred, cell_size=p["hog_cell"], bins=p["hog_bins"])


def feat_m5(gray, params=None):
    """M5 - HE + Gaussian -> (LBP + HOG) noi va chuan hoa L2. De xuat chinh."""
    p = _params(params)
    eq = pp.hist_equalize(gray)
    blurred = filters.gaussian_blur(eq, size=p["gauss_size"])
    lbp_vec = lbp_mod.spatial_lbp_histogram(eq, grid=p["lbp_grid"], radius=p["lbp_radius"])
    hog_vec = hog_mod.hog_descriptor(blurred, cell_size=p["hog_cell"], bins=p["hog_bins"])
    # Chuan hoa rieng tung nhanh roi noi -> tranh mot nhanh lan at ve thang do
    combined = np.concatenate([pp.l2_normalize(lbp_vec), pp.l2_normalize(hog_vec)])
    return pp.l2_normalize(combined)


# Bang tra cuu mo hinh -> ham dac trung + mo ta
MODELS = {
    "M1": (feat_m1, "Resize -> Gray -> Raw Pixel -> KNN"),
    "M2": (feat_m2, "Resize -> Gray -> HE -> Raw Pixel -> KNN"),
    "M3": (feat_m3, "Gray -> HE -> LBP histogram -> KNN"),
    "M4": (feat_m4, "Gray -> Gaussian -> Sobel -> HOG -> KNN"),
    "M5": (feat_m5, "HE + Gaussian -> LBP + HOG -> KNN  (de xuat)"),
}


def extract_features(imgs, model="M5", params=None):
    """Trich xuat dac trung cho mot list anh xam theo mo hinh chi dinh."""
    func = MODELS[model][0]
    return np.array([func(im, params) for im in imgs])
