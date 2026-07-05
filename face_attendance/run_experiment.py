#!/usr/bin/env python3
"""
run_experiment.py
=================
Chay toan bo baseline M1..M5 tren dataset khuon mat va luu ket qua dinh luong.

Cach dung:
    python run_experiment.py --data face_attendance/dataset --tag self
    python run_experiment.py --data data/public/orl_att --tag public --size 92 112

Dau ra (trong results/):
    metrics/<tag>_results.csv         : accuracy, macro-P/R/F1 cho tung mo hinh
    metrics/<tag>_report.json         : bao cao chi tiet theo lop
    confusion_matrices/<tag>_<M>.png  : confusion matrix tung mo hinh
    metrics/<tag>_compare.png         : bieu do so sanh accuracy & macro-F1

KNN, LBP, HOG, metrics deu la thuat toan TU CAI trong src/ (khong dung API hop den).
"""

import os
import csv
import json
import time
import argparse

import numpy as np

from src import dataset as ds
from src import features as ft
from src import knn as knn_mod
from src import metrics as mt
from src import visualization as viz


def run(data_dir, tag, size, k, out_root="results"):
    print(f"\n=== THI NGHIEM: {tag} | du lieu: {data_dir} | anh {size} | k={k} ===")
    splits = ds.make_person_splits(data_dir)
    stats = ds.split_stats(splits)
    for name in ("train", "val", "test"):
        print(f"  {name:5s}: {stats[name]['total']} anh, "
              f"{len(stats[name]['per_person'])} nguoi")

    csv_dir = os.path.join("data", "splits")
    ds.write_split_csv(splits, csv_dir)
    print(f"  -> Da ghi metadata split vao {csv_dir}/")

    # Nap anh (chi lam 1 lan, dung chung cho moi mo hinh)
    tr_imgs, y_train = ds.load_split_arrays(splits["train"], size)
    te_imgs, y_test = ds.load_split_arrays(splits["test"], size)
    if len(te_imgs) == 0:
        raise SystemExit("[LOI] Tap test rong. Kiem tra lai du lieu/quy uoc ten file.")

    labels = np.unique(np.concatenate([y_train, y_test]))
    metrics_dir = os.path.join(out_root, "metrics")
    cm_dir = os.path.join(out_root, "confusion_matrices")
    os.makedirs(metrics_dir, exist_ok=True)

    rows = []
    reports = {}
    for model in ("M1", "M2", "M3", "M4", "M5"):
        t0 = time.time()
        X_train = ft.extract_features(tr_imgs, model)
        X_test = ft.extract_features(te_imgs, model)

        clf = knn_mod.KNN(k=k)
        clf.fit(X_train, y_train)
        y_pred, _ = clf.predict(X_test)

        rep = mt.classification_report(y_test, y_pred, labels)
        cm, cm_labels = mt.confusion_matrix(y_test, y_pred, labels)
        dt = time.time() - t0

        viz.plot_confusion_matrix(
            cm, cm_labels, f"{tag} - {model}",
            os.path.join(cm_dir, f"{tag}_{model}.png"))

        rows.append({
            "model": model,
            "pipeline": ft.MODELS[model][1],
            "feat_dim": int(X_train.shape[1]),
            "accuracy": rep["accuracy"],
            "macro_precision": rep["macro"]["precision"],
            "macro_recall": rep["macro"]["recall"],
            "macro_f1": rep["macro"]["f1"],
            "time_sec": round(dt, 2),
        })
        reports[model] = rep
        print(f"  {model}: acc={rep['accuracy']:.3f}  macroF1={rep['macro']['f1']:.3f}  "
              f"dim={X_train.shape[1]}  ({dt:.1f}s)")

    # Ghi CSV ket qua
    csv_path = os.path.join(metrics_dir, f"{tag}_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(metrics_dir, f"{tag}_report.json"), "w", encoding="utf-8") as fh:
        json.dump(reports, fh, ensure_ascii=False, indent=2)

    # Bieu do so sanh
    models = [r["model"] for r in rows]
    viz.plot_metric_bars(models, [r["accuracy"] for r in rows],
                         f"{tag} - Accuracy theo mo hinh", "Accuracy",
                         os.path.join(metrics_dir, f"{tag}_accuracy.png"))
    viz.plot_metric_bars(models, [r["macro_f1"] for r in rows],
                         f"{tag} - Macro-F1 theo mo hinh", "Macro-F1",
                         os.path.join(metrics_dir, f"{tag}_macroF1.png"))

    print(f"  -> Ket qua: {csv_path}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Chay baseline M1..M5")
    ap.add_argument("--data", default="face_attendance/dataset",
                    help="Thu muc anh (ten file User.<id>.<idx>.jpg)")
    ap.add_argument("--tag", default="self", help="Nhan cho bo ket qua")
    ap.add_argument("--size", nargs=2, type=int, default=[100, 100],
                    help="Kich thuoc chuan hoa (H W)")
    ap.add_argument("--k", type=int, default=3, help="So lang gieng KNN")
    args = ap.parse_args()
    run(args.data, args.tag, tuple(args.size), args.k)


if __name__ == "__main__":
    main()
