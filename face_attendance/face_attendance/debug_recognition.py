#!/usr/bin/env python3
"""
debug_recognition.py
=====================
Script CHAN DOAN vi sao he thong bao "NGUOI LA (unknown)".
Chay ngay trong thu muc face_attendance/face_attendance (cung cap voi app.py):

    python debug_recognition.py

Khong can webcam. Script se:
  1. Dem so anh trong dataset/ theo tung student_id (tu ten file User.<id>.<idx>.jpg)
  2. Kiem tra models/ da duoc tao/cap nhat gan day chua, doc knn_config.json + threshold.json
  3. Doi chieu nhan (labels) trong models/train_labels.npy voi student_id trong dataset/
  4. Lay MOI anh trong dataset/, du doan bang chinh model hien tai, in ra khoang cach
     trung binh toi k lang gieng -> so sanh voi threshold -> biet chinh xac vi sao
     bi tu choi (thieu du lieu, sai id, hay chi la khoang cach hoi vuot nguong).
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import config
from pipeline_adapter import load_model_dir
from src import dataset as ds

print("=" * 70)
print("1. ANH TRONG DATASET/ (theo student_id tu ten file)")
print("=" * 70)
files = ds.list_images(config.DATASET_DIR)
by_id = {}
for f in files:
    pid = ds.parse_person_id(f)
    by_id.setdefault(pid, []).append(f)

if not by_id:
    print(f"[LOI NGHIEM TRONG] Khong tim thay anh nao trong '{config.DATASET_DIR}'.")
    print("   -> Ban chua dang ky anh khuon mat, hoac dang chay sai thu muc lam viec.")
    sys.exit(1)

for pid, flist in sorted(by_id.items(), key=lambda kv: (kv[0] is None, kv[0])):
    print(f"  student_id = {pid}: {len(flist)} anh")

print()
print("=" * 70)
print("2. THU MUC models/ (khnn_config, threshold)")
print("=" * 70)
if not os.path.exists(os.path.join(config.MODELS_DIR, "train_features.npy")):
    print(f"[LOI NGHIEM TRONG] Chua co '{config.MODELS_DIR}/train_features.npy'.")
    print("   -> Ban CHUA bam Huan luyen (hoac train that bai). Hay vao trang")
    print("      'Huan luyen mo hinh' tren web va bam 'Bat dau Huan luyen'.")
    sys.exit(1)

mtime = os.path.getmtime(os.path.join(config.MODELS_DIR, "train_features.npy"))
import datetime
print(f"  models/train_features.npy cap nhat luc: "
      f"{datetime.datetime.fromtimestamp(mtime).strftime('%d/%m/%Y %H:%M:%S')}")

with open(os.path.join(config.MODELS_DIR, "knn_config.json"), encoding="utf-8") as fh:
    knn_cfg = json.load(fh)
with open(os.path.join(config.MODELS_DIR, "threshold.json"), encoding="utf-8") as fh:
    thr_cfg = json.load(fh)
with open(os.path.join(config.MODELS_DIR, "label_map.json"), encoding="utf-8") as fh:
    label_map = json.load(fh)

print(f"  knn_config.json  = {knn_cfg}")
print(f"  threshold.json   = {thr_cfg}")
print(f"  label_map.json   = {label_map}")

y_train = np.load(os.path.join(config.MODELS_DIR, "train_labels.npy"))
trained_ids = sorted(set(int(v) for v in y_train))
dataset_ids = sorted(set(pid for pid in by_id if pid is not None))

print()
print("=" * 70)
print("3. DOI CHIEU: id trong dataset/  vs  id da duoc HUAN LUYEN trong models/")
print("=" * 70)
print(f"  id trong dataset/           : {dataset_ids}")
print(f"  id da train (train_labels)  : {trained_ids}")
missing = sorted(set(dataset_ids) - set(trained_ids))
if missing:
    print(f"[CANH BAO] Cac id CO ANH nhung CHUA duoc train: {missing}")
    print("   -> Model dang dung la BAN CU, chua thay anh moi nhat cua ban.")
    print("      Hay bam lai 'Huan luyen mo hinh' tren web (hoac chay lai")
    print("      build_model_files.py), roi RESTART python app.py.")
else:
    print("  OK - tat ca id trong dataset/ da co trong models/.")

print()
print("=" * 70)
print("4. DU DOAN THU: chay chinh model hien tai tren TUNG anh trong dataset/")
print("=" * 70)
adapter = load_model_dir(config.MODELS_DIR)
print(f"  (dang dung k={adapter.clf.k}, threshold={adapter.clf.threshold})")
print()

summary = {}
for pid, flist in sorted(by_id.items(), key=lambda kv: (kv[0] is None, kv[0])):
    if pid is None:
        continue
    dists = []
    correct = 0
    for f in flist:
        img = ds.load_gray(f, adapter.size)
        label, dist, is_known = adapter.predict_face(img)
        dists.append(dist)
        if is_known and label == pid:
            correct += 1
    dists = np.array(dists)
    summary[pid] = (correct, len(flist), dists.mean(), dists.min(), dists.max())

print(f"{'student_id':>10} | {'dung/tong':>10} | {'d_TB':>7} | {'d_MIN':>7} | {'d_MAX':>7} | ten (label_map)")
print("-" * 80)
for pid, (correct, total, dmean, dmin, dmax) in summary.items():
    name = label_map.get(str(pid), "???")
    flag = "OK" if correct == total else ("MOT PHAN" if correct > 0 else "LUON UNKNOWN")
    print(f"{pid:>10} | {correct:>4}/{total:<5} | {dmean:>7.3f} | {dmin:>7.3f} | {dmax:>7.3f} | {name}  [{flag}]")

print()
print(f"  Nguong T hien tai (threshold.json) = {thr_cfg['threshold']}")
print("  -> Neu d_TB (hoac d_MIN) cua ID cua ban CHI NHINH HON nguong T mot chut,")
print("     giai phap nhanh la TANG threshold trong models/threshold.json (vd 0.63 -> 0.75-0.85)")
print("     roi RESTART python app.py (khong can train lai).")
print()
print("  Neu 'dung/tong' = 0/N (LUON UNKNOWN) va khoang cach RAT LON (vd > 1.0):")
print("     nhieu kha nang anh dang ky (dataset/) va anh luc dien danh khac nhau")
print("     qua nhieu (anh sang, goc mat, crop mat sai) -> nen dang ky lai anh")
print("     trong dieu kien anh sang giong luc diem danh thuc te.")