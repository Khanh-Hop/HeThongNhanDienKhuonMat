#!/usr/bin/env python3
"""
run_parameter_sweep.py
======================
Khao sat tham so bat buoc (moi ky thuat >= 3 gia tri). Danh gia dinh luong
tren tap validation de KHONG dung tap test khi chon tham so.

Cac phep quet:
    - Gaussian kernel size : [1(khong loc), 3, 5, 7]   (M4)
    - LBP grid             : [4x4, 8x8, 12x12]          (M3)
    - HOG cell size        : [4, 8, 16]                 (M4)
    - HOG orientation bins : [6, 9, 12]                 (M4)
    - KNN k                : [1, 3, 5, 7]               (M5)

Dau ra:
    results/parameter_sweep/<ten>.csv  + <ten>.png cho tung phep quet.

Toan bo dung thuat toan TU CAI trong src/.
"""

import os
import csv
import argparse
import numpy as np

from src import dataset as ds
from src import features as ft
from src import knn as knn_mod
from src import metrics as mt
from src import visualization as viz

OUT = os.path.join("results", "parameter_sweep")


def _eval(tr_imgs, y_train, va_imgs, y_val, model, params, k=3):
    """Trich dac trung theo params, chay KNN, tra ve (accuracy, macro_f1)."""
    X_tr = ft.extract_features(tr_imgs, model, params)
    X_va = ft.extract_features(va_imgs, model, params)
    clf = knn_mod.KNN(k=k).fit(X_tr, y_train)
    y_pred, _ = clf.predict(X_va)
    rep = mt.classification_report(y_val, y_pred, np.unique(y_train))
    return rep["accuracy"], rep["macro"]["f1"]


def _save(name, xlabel, xs, acc, f1):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([xlabel, "accuracy", "macro_f1"])
        for x, a, f in zip(xs, acc, f1):
            w.writerow([x, round(a, 4), round(f, 4)])
    viz.plot_line([str(x) for x in xs],
                  {"accuracy": acc, "macro_f1": f1},
                  f"Khao sat {name}", xlabel, "Diem so",
                  os.path.join(OUT, f"{name}.png"))
    print(f"  [{name}] " + "  ".join(f"{x}:F1={f:.3f}" for x, f in zip(xs, f1)))


def run(data_dir, size, out_root="results"):
    global OUT
    OUT = os.path.join(out_root, "parameter_sweep")
    print(f"\n=== KHAO SAT THAM SO | du lieu: {data_dir} ===")
    splits = ds.make_person_splits(data_dir)
    tr_imgs, y_train = ds.load_split_arrays(splits["train"], size)
    va_imgs, y_val = ds.load_split_arrays(splits["val"], size)
    print(f"  train={len(tr_imgs)}  val={len(va_imgs)}")

    # 1) Gaussian kernel size (dung M4)
    xs = [1, 3, 5, 7]
    acc, f1 = zip(*[_eval(tr_imgs, y_train, va_imgs, y_val, "M4", {"gauss_size": g}) for g in xs])
    _save("gaussian_kernel", "Gaussian size (1=khong loc)", xs, list(acc), list(f1))

    # 2) LBP grid (dung M3)
    grids = [(4, 4), (8, 8), (12, 12)]
    acc, f1 = zip(*[_eval(tr_imgs, y_train, va_imgs, y_val, "M3", {"lbp_grid": g}) for g in grids])
    _save("lbp_grid", "LBP grid", [f"{a}x{b}" for a, b in grids], list(acc), list(f1))

    # 3) HOG cell size (dung M4)
    xs = [4, 8, 16]
    acc, f1 = zip(*[_eval(tr_imgs, y_train, va_imgs, y_val, "M4", {"hog_cell": c}) for c in xs])
    _save("hog_cell_size", "HOG cell size", xs, list(acc), list(f1))

    # 4) HOG orientation bins (dung M4)
    xs = [6, 9, 12]
    acc, f1 = zip(*[_eval(tr_imgs, y_train, va_imgs, y_val, "M4", {"hog_bins": b}) for b in xs])
    _save("hog_bins", "HOG orientation bins", xs, list(acc), list(f1))

    # 5) KNN k (dung M5 - phuong phap de xuat)
    xs = [1, 3, 5, 7]
    acc, f1 = zip(*[_eval(tr_imgs, y_train, va_imgs, y_val, "M5", None, k=k) for k in xs])
    _save("knn_k", "KNN k", xs, list(acc), list(f1))

    print(f"  -> Ket qua trong {OUT}/")


def main():
    ap = argparse.ArgumentParser(description="Khao sat tham so tren tap validation")
    ap.add_argument("--data", default="face_attendance/dataset")
    ap.add_argument("--size", nargs=2, type=int, default=[100, 100])
    args = ap.parse_args()
    run(args.data, tuple(args.size))


if __name__ == "__main__":
    main()
