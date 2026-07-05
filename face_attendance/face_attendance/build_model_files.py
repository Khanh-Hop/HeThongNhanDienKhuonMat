#!/usr/bin/env python3
"""
build_model_files.py
=====================
THAY THE cho trainer.yml (LBPHFaceRecognizer hop den) VA cho
build_feature_database.py (mot file .npz gop) bang 5 FILE MODEL TU CAI,
tach rieng tung thanh phan de dung voi bao cao va de kiem tra:

    models/
    ├── train_features.npy   # ma tran dac trung LBP+HOG (n_mau x d), dtype float64
    ├── train_labels.npy     # nhan person_id tuong ung tung dong cua X (n_mau,)
    ├── label_map.json       # {"<person_id>": "Ten sinh vien"}  -> lay tu bang students
    ├── knn_config.json      # {"k": 3, "model": "M5", "size": [100, 100]}
    └── threshold.json       # {"threshold": 0.63}  -> nguong T tu choi nguoi la

Quy trinh trich dac trung KHONG doi so voi truoc: dung pipeline tu cai trong
src/ (HE + Gaussian -> LBP + HOG, mo hinh M5), khong dung cv2.face,
skimage.feature, sklearn.neighbors.

Cach dung:
    python build_model_files.py
    python build_model_files.py --data dataset --out models --model M5 --k 3 --threshold 0.63
"""

import os
import sys
import json
import argparse
import numpy as np

# Cho phep import package src/ o thu muc goc du an (mot cap tren face_attendance/)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import dataset as ds
from src import features as ft

try:
    # Lay ten sinh vien that tu MySQL de dien label_map.json (neu co the ket noi)
    from database import get_all_students
except Exception:
    get_all_students = None


def _load_label_map(person_ids):
    """
    Tra ve dict {person_id(str): ten_hien_thi}.
    Uu tien lay ten that tu bang `students` trong MySQL; neu khong ket noi
    duoc DB (vi du chay ngoai web app) thi dien tam "Nguoi <id>".
    """
    names = {}
    if get_all_students is not None:
        try:
            for s in get_all_students():
                names[int(s["id"])] = s["full_name"]
        except Exception as e:
            print(f"[CANH BAO] Khong doc duoc ten sinh vien tu DB ({e}). "
                  f"Dung ten tam thoi.")
    return {str(pid): names.get(pid, f"Nguoi {pid}") for pid in person_ids}


def build(data_dir, out_dir, model="M5", size=(100, 100), k=3, threshold=0.63):
    files = ds.list_images(data_dir)
    imgs, y = [], []
    for f in files:
        pid = ds.parse_person_id(f)
        if pid is None:
            continue
        imgs.append(ds.load_gray(f, size))
        y.append(pid)
    if not imgs:
        raise SystemExit(f"[LOI] Khong co anh hop le trong {data_dir} "
                          f"(quy uoc ten file: User.<id>.<idx>.jpg)")

    person_ids = sorted(set(y))
    print(f"[INFO] Trich dac trung {model} cho {len(imgs)} anh "
          f"({len(person_ids)} nguoi)...")
    X = ft.extract_features(imgs, model)
    y = np.array(y)

    os.makedirs(out_dir, exist_ok=True)

    # 1) train_features.npy + 2) train_labels.npy
    np.save(os.path.join(out_dir, "train_features.npy"), X)
    np.save(os.path.join(out_dir, "train_labels.npy"), y)

    # 3) label_map.json
    label_map = _load_label_map(person_ids)
    with open(os.path.join(out_dir, "label_map.json"), "w", encoding="utf-8") as fh:
        json.dump(label_map, fh, ensure_ascii=False, indent=2)

    # 4) knn_config.json
    knn_config = {"k": int(k), "model": model, "size": list(size)}
    with open(os.path.join(out_dir, "knn_config.json"), "w", encoding="utf-8") as fh:
        json.dump(knn_config, fh, ensure_ascii=False, indent=2)

    # 5) threshold.json
    with open(os.path.join(out_dir, "threshold.json"), "w", encoding="utf-8") as fh:
        json.dump({"threshold": float(threshold)}, fh, ensure_ascii=False, indent=2)

    print(f"[OK] Da luu model tu cai vao '{out_dir}/':")
    print(f"     train_features.npy  shape={X.shape}")
    print(f"     train_labels.npy    shape={y.shape}")
    print(f"     label_map.json      {len(label_map)} nguoi")
    print(f"     knn_config.json     {knn_config}")
    print(f"     threshold.json      threshold={threshold}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(
        description="Xay 5 file model tu cai (thay trainer.yml + feature_db.npz)")
    ap.add_argument("--data", default=os.path.join(_HERE, "dataset"))
    ap.add_argument("--out", default=os.path.join(_HERE, "models"))
    ap.add_argument("--model", default="M5")
    ap.add_argument("--size", nargs=2, type=int, default=[100, 100])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.63)
    args = ap.parse_args()
    build(args.data, args.out, args.model, tuple(args.size), args.k, args.threshold)


if __name__ == "__main__":
    main()
