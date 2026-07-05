#!/usr/bin/env python3
"""
run_unknown_detection.py
========================
Thi nghiem TU CHOI NGUOI LA (unknown rejection) - diem manh cua phuong an 3.

Y tuong:
    - Train: chi dung anh KNOWN cua dataset tu chup (7 nguoi da dang ky).
    - Test known  : tap test cua nguoi da dang ky.
    - Test unknown: anh cua nguoi KHONG nam trong danh sach dang ky
                    (mac dinh lay tu thu muc dataset/ - cac ID khong trung known).
    - Quet nguong khoang cach T: neu mean-distance toi k lang gieng > T -> unknown.

Dau ra:
    results/metrics/unknown_threshold_sweep.csv  (T, FAR, FRR, known/unknown recall)
    results/metrics/unknown_far_frr.png          (do thi FAR/FRR theo T)

Su dung KNN + metrics TU CAI trong src/.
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


def collect_unknown_paths(unknown_dir, known_ids, size):
    """
    Nap anh unknown: moi anh trong unknown_dir co person_id KHONG thuoc known_ids.
    Gan nhan -1. Tra ve (imgs, y).
    """
    imgs, y = [], []
    for f in ds.list_images(unknown_dir):
        pid = ds.parse_person_id(f)
        if pid is None or pid in known_ids:
            continue
        imgs.append(ds.load_gray(f, size))
        y.append(knn_mod.UNKNOWN_LABEL)
    return imgs, np.array(y)


def run(known_dir, unknown_dir, size, k, model, out_root="results"):
    print(f"\n=== UNKNOWN DETECTION | model={model} | k={k} ===")
    splits = ds.make_person_splits(known_dir)
    tr_imgs, y_train = ds.load_split_arrays(splits["train"], size)
    known_test_imgs, y_known = ds.load_split_arrays(splits["test"], size)
    known_ids = set(int(i) for i in np.unique(y_train))

    unk_imgs, y_unk = collect_unknown_paths(unknown_dir, known_ids, size)
    if len(unk_imgs) == 0:
        raise SystemExit(f"[LOI] Khong tim thay anh unknown trong {unknown_dir} "
                         f"(cac ID phai khac known {sorted(known_ids)}).")
    print(f"  train known : {len(tr_imgs)} anh, {len(known_ids)} nguoi")
    print(f"  test known  : {len(known_test_imgs)} anh")
    print(f"  test unknown: {len(unk_imgs)} anh")

    # Trich dac trung 1 lan
    X_train = ft.extract_features(tr_imgs, model)
    X_known = ft.extract_features(known_test_imgs, model)
    X_unk = ft.extract_features(unk_imgs, model)

    clf = knn_mod.KNN(k=k).fit(X_train, y_train)
    # Nhan du doan danh tinh (chua ap nguong) + khoang cach quyet dinh
    pred_known, dist_known = clf.predict(X_known)
    _, dist_unk = clf.predict(X_unk)

    # Chon dai gia tri T tu phan bo khoang cach
    all_d = np.concatenate([dist_known, dist_unk])
    ts = np.quantile(all_d, np.linspace(0.1, 0.9, 9))

    rows = []
    for T in ts:
        # Ap nguong: known bi tu choi neu dist > T; unknown duoc chap nhan neu dist > T
        yk_pred = np.where(dist_known > T, knn_mod.UNKNOWN_LABEL, pred_known)
        yu_pred = np.where(dist_unk > T, knn_mod.UNKNOWN_LABEL, 0)  # 0 = "bi nhan la known"
        y_true = np.concatenate([y_known, y_unk])
        y_pred = np.concatenate([yk_pred, yu_pred])
        r = mt.far_frr(y_true, y_pred)
        rows.append({"T": round(float(T), 4), **r})
        print(f"  T={T:7.4f}  FAR={r['FAR']:.3f}  FRR={r['FRR']:.3f}  "
              f"knownRecall={r['known_recall']:.3f}  unknownRecall={r['unknown_recall']:.3f}")

    metrics_dir = os.path.join(out_root, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    csv_path = os.path.join(metrics_dir, "unknown_threshold_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    viz.plot_line(
        [r["T"] for r in rows],
        {"FAR": [r["FAR"] for r in rows],
         "FRR": [r["FRR"] for r in rows],
         "known_recall": [r["known_recall"] for r in rows],
         "unknown_recall": [r["unknown_recall"] for r in rows]},
        f"Unknown detection ({model}) - FAR/FRR theo nguong T",
        "Nguong T", "Ty le",
        os.path.join(metrics_dir, "unknown_far_frr.png"))

    # De xuat T can bang (nho hoa FAR+FRR)
    best = min(rows, key=lambda r: r["FAR"] + r["FRR"])
    print(f"\n  -> T de xuat (can bang FAR+FRR): T={best['T']} "
          f"(FAR={best['FAR']}, FRR={best['FRR']})")
    print(f"  -> Ket qua: {csv_path}")
    return rows, best


def main():
    ap = argparse.ArgumentParser(description="Thi nghiem tu choi nguoi la")
    ap.add_argument("--known", default="face_attendance/dataset")
    ap.add_argument("--unknown", default="dataset")
    ap.add_argument("--size", nargs=2, type=int, default=[100, 100])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--model", default="M5")
    args = ap.parse_args()
    run(args.known, args.unknown, tuple(args.size), args.k, args.model)


if __name__ == "__main__":
    main()
