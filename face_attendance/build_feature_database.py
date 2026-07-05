#!/usr/bin/env python3
"""
build_feature_database.py
=========================
Thay the cho train_model.py cu (vốn tao trainer.yml bang LBPHFaceRecognizer
hop den). Script nay trich xuat dac trung bang PIPELINE TU CAI (M5: HE +
Gaussian -> LBP + HOG) cho toan bo anh known va luu thanh feature database
(.npz) de web/demo doi chieu bang KNN tu cai.

Cach dung:
    python build_feature_database.py --data face_attendance/dataset \
        --out results/feature_db.npz --model M5

File .npz gom:
    X      : ma tran dac trung (n_mau x d)
    y      : nhan person_id
    model  : ten mo hinh dac trung
    size   : kich thuoc anh chuan hoa
"""

import os
import argparse
import numpy as np

from src import dataset as ds
from src import features as ft


def build(data_dir, out_path, model="M5", size=(100, 100)):
    files = ds.list_images(data_dir)
    imgs, y = [], []
    for f in files:
        pid = ds.parse_person_id(f)
        if pid is None:
            continue
        imgs.append(ds.load_gray(f, size))
        y.append(pid)
    if not imgs:
        raise SystemExit(f"[LOI] Khong co anh hop le trong {data_dir}")

    print(f"[INFO] Trich dac trung {model} cho {len(imgs)} anh "
          f"({len(set(y))} nguoi)...")
    X = ft.extract_features(imgs, model)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, X=X, y=np.array(y),
                        model=model, size=np.array(size))
    print(f"[OK] Da luu feature database: {out_path}  (X shape={X.shape})")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Xay feature database (thay LBPH)")
    ap.add_argument("--data", default="face_attendance/dataset")
    ap.add_argument("--out", default="results/feature_db.npz")
    ap.add_argument("--model", default="M5")
    ap.add_argument("--size", nargs=2, type=int, default=[100, 100])
    args = ap.parse_args()
    build(args.data, args.out, args.model, tuple(args.size))


if __name__ == "__main__":
    main()
