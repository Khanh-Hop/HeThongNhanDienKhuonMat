"""
dataset.py
==========
Nap du lieu khuon mat, tao split train/val/test va metadata CSV.

Quy uoc ten file anh tu chup: User.<person_id>.<index>.jpg
  - person_id : nhan lop (danh tinh)
  - index     : so thu tu anh cua nguoi do

Chia split THEO TUNG NGUOI (per-person) chu khong ngau nhien toan cuc, de
moi nguoi deu xuat hien trong train/val/test. Trong tap self-collected khong
co nhan dieu kien anh sang chi tiet, nen ta chia theo index anh (anh dau ->
train, anh giua -> val, anh cuoi -> test) va ghi chu gioi han nay trong bao cao.

Su dung PIL de doc anh (I/O hop le), khong dung thuat toan hop den.
"""

import os
import glob
import csv
import numpy as np
from PIL import Image

from . import preprocessing as pp


def parse_person_id(filename):
    """Lay person_id tu ten file 'User.<id>.<index>.jpg'. Tra ve None neu sai quy uoc."""
    base = os.path.basename(filename)
    parts = base.split(".")
    if len(parts) < 3:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def load_gray(path, size=(100, 100)):
    """Doc anh, chuyen xam (tu cai) va resize (tu cai) ve 'size'."""
    img = Image.open(path)
    arr = np.array(img)
    gray = pp.rgb_to_gray(arr)
    if gray.shape[:2] != tuple(size):
        gray = pp.resize_nn(gray, size)
    return gray


def list_images(folder):
    """Liet ke moi file anh trong thu muc (khong de quy)."""
    exts = ("*.jpg", "*.jpeg", "*.png", "*.pgm", "*.bmp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
        files.extend(glob.glob(os.path.join(folder, e.upper())))
    return sorted(set(files))


def make_person_splits(folder, ratios=(0.6, 0.2, 0.2), seed=42):
    """
    Tao split per-person tu thu muc anh dat ten theo quy uoc User.id.idx.jpg.

    Tra ve dict {'train': [...], 'val': [...], 'test': [...]} moi phan tu la
    dict {path, person_id, index, split}.
    Chia theo thu tu index anh cua tung nguoi (khong ngau nhien) de tap test
    gom cac anh chup sau, khac thoi diem train -> danh gia khach quan hon.
    """
    files = list_images(folder)
    by_person = {}
    for f in files:
        pid = parse_person_id(f)
        if pid is None:
            continue
        by_person.setdefault(pid, []).append(f)

    r_train, r_val, _ = ratios
    splits = {"train": [], "val": [], "test": []}
    for pid, paths in sorted(by_person.items()):
        paths = sorted(paths, key=lambda p: _index_of(p))
        n = len(paths)
        n_tr = int(round(n * r_train))
        n_va = int(round(n * r_val))
        for i, p in enumerate(paths):
            if i < n_tr:
                split = "train"
            elif i < n_tr + n_va:
                split = "val"
            else:
                split = "test"
            splits[split].append({
                "path": p, "person_id": pid,
                "index": _index_of(p), "split": split,
            })
    return splits


def _index_of(path):
    parts = os.path.basename(path).split(".")
    try:
        return int(parts[2])
    except (IndexError, ValueError):
        return 0


def load_split_arrays(entries, size=(100, 100)):
    """
    Nap danh sach entry (tu make_person_splits) thanh (list_gray_images, labels).
    Tra ve (imgs, y) voi imgs la list anh xam da resize, y la mang person_id.
    """
    imgs, y = [], []
    for e in entries:
        imgs.append(load_gray(e["path"], size))
        y.append(e["person_id"])
    return imgs, np.array(y)


def load_unknown(folder, size=(100, 100), label=-1):
    """
    Nap toan bo anh trong 'folder' lam tap UNKNOWN (nguoi la). Gan nhan -1.
    Dung cho thi nghiem tu choi nguoi la.
    """
    imgs, y = [], []
    for f in list_images(folder):
        imgs.append(load_gray(f, size))
        y.append(label)
    return imgs, np.array(y)


def write_split_csv(splits, out_dir):
    """Ghi train.csv, val.csv, test.csv (metadata) vao out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for split_name, entries in splits.items():
        path = os.path.join(out_dir, f"{split_name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["filename", "person_id", "index", "condition", "source", "split"])
            for e in entries:
                w.writerow([e["path"], e["person_id"], e["index"],
                            "normal", "self", split_name])
        written[split_name] = path
    return written


def split_stats(splits):
    """Bang thong ke so anh moi nguoi tren tung tap (dict)."""
    stats = {}
    for split_name, entries in splits.items():
        per_person = {}
        for e in entries:
            per_person[e["person_id"]] = per_person.get(e["person_id"], 0) + 1
        stats[split_name] = {"total": len(entries), "per_person": per_person}
    return stats
