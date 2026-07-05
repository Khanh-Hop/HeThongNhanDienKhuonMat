"""
test_algorithms.py
==================
Unit test nho cho cac thuat toan TU CAI trong src/. Doi chieu tinh dung dan
cua tung ham, khong goi thuat toan hop den.

Chay:  python -m pytest tests/ -q   (hoac)  python tests/test_algorithms.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocessing as pp
from src import filters
from src import lbp as lbp_mod
from src import hog as hog_mod
from src import knn as knn_mod
from src import metrics as mt


def test_rgb_to_gray():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    img[..., 0] = 255  # anh do thuan
    gray = pp.rgb_to_gray(img)
    assert np.allclose(gray, round(0.299 * 255)), gray
    # anh xam giu nguyen
    g2 = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    assert np.array_equal(pp.rgb_to_gray(g2), g2)


def test_hist_equalize_range():
    rng = np.random.default_rng(0)
    gray = (rng.random((32, 32)) * 100).astype(np.uint8)  # doi tuong toi
    eq = pp.hist_equalize(gray)
    assert eq.max() >= gray.max()          # keo dan tuong phan
    assert eq.min() == 0 and eq.max() == 255


def test_gaussian_kernel_sum_one():
    k = filters.gaussian_kernel(5)
    assert abs(k.sum() - 1.0) < 1e-9
    assert k.shape == (5, 5)
    assert k[2, 2] == k.max()               # dinh o giua


def test_convolve_identity():
    gray = np.arange(25, dtype=np.float64).reshape(5, 5)
    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float64)
    out = filters.convolve2d(gray, identity)
    assert np.allclose(out, gray)


def test_sobel_detects_edge():
    gray = np.zeros((10, 10), dtype=np.float64)
    gray[:, 5:] = 255                       # canh doc o cot 5
    gx, gy, mag, _ = filters.sobel_gradients(gray)
    assert mag[5, 5] > mag[5, 0]            # phan ung manh tai canh
    assert abs(gx[5, 4]) > abs(gy[5, 4])   # gradient chu yeu theo phuong x


def test_edge_map_binary():
    gray = np.zeros((20, 20), dtype=np.float64)
    gray[:, 10:] = 255                      # canh doc
    edges = filters.edge_map(gray, threshold=0.3, blur_size=1)
    assert set(np.unique(edges)).issubset({0, 255})   # nhi phan
    assert edges[:, 8:12].sum() > 0                    # co canh quanh cot 10
    assert edges[:, 0:5].sum() == 0                    # vung phang khong co canh


def test_lbp_uniform_region():
    gray = np.full((5, 5), 100, dtype=np.uint8)  # vung phang
    lbp = lbp_mod.lbp_image(gray)
    # tat ca lan can == trung tam -> (>=) true -> ma 255
    assert np.all(lbp == 255)


def test_lbp_histogram_normalized():
    rng = np.random.default_rng(1)
    gray = (rng.random((30, 30)) * 255).astype(np.uint8)
    h = lbp_mod.spatial_lbp_histogram(gray, grid=(2, 2))
    assert h.shape[0] == 2 * 2 * 256
    # moi o histogram chuan hoa -> tong ~ so o
    assert abs(h.sum() - 4.0) < 1e-3


def test_hog_dim_stable():
    rng = np.random.default_rng(2)
    gray = (rng.random((64, 64)) * 255).astype(np.uint8)
    v = hog_mod.hog_descriptor(gray, cell_size=8, bins=9)
    # 64/8=8 cell; block 2x2 -> 7x7 block; 7*7*2*2*9 = 1764
    assert v.shape[0] == 7 * 7 * 2 * 2 * 9, v.shape


def test_knn_basic():
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    y = np.array([0, 0, 1, 1])
    clf = knn_mod.KNN(k=1).fit(X, y)
    pred, _ = clf.predict(np.array([[0.05], [5.05]]))
    assert list(pred) == [0, 1]


def test_knn_unknown_threshold():
    X = np.array([[0.0], [0.1]])
    y = np.array([0, 0])
    clf = knn_mod.KNN(k=1, threshold=1.0).fit(X, y)
    pred, _ = clf.predict(np.array([[10.0]]))  # rat xa -> unknown
    assert pred[0] == knn_mod.UNKNOWN_LABEL


def test_metrics_perfect():
    y = np.array([0, 1, 2, 0])
    rep = mt.precision_recall_f1(y, y)
    assert rep["accuracy"] == 1.0
    assert rep["macro"]["f1"] == 1.0


def test_far_frr():
    # 2 known (dung), 2 unknown (1 bi nham thanh known)
    y_true = np.array([1, 2, -1, -1])
    y_pred = np.array([1, 2, -1, 1])
    r = mt.far_frr(y_true, y_pred)
    assert r["FAR"] == 0.5           # 1/2 unknown bi nham
    assert r["FRR"] == 0.0
    assert r["known_recall"] == 1.0
    assert r["unknown_recall"] == 0.5


def _run_all():
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for f in funcs:
        f()
        print(f"  [PASS] {f.__name__}")
        passed += 1
    print(f"\n{passed}/{len(funcs)} test PASSED")


if __name__ == "__main__":
    _run_all()
