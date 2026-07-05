"""
metrics.py
==========
Cac chi so danh gia TU CAI DAT bang NumPy, tinh tu confusion matrix.

    - confusion_matrix : ma tran nham lan
    - precision_recall_f1 : theo tung lop + macro-average
    - accuracy_score
    - classification_report : bang tong hop (dict)
    - far_frr : False Accept Rate / False Reject Rate cho unknown detection

Khong dung sklearn.metrics.
"""

import numpy as np


def confusion_matrix(y_true, y_pred, labels=None):
    """
    Ma tran nham lan. Hang = nhan that, cot = nhan du doan.
    Tra ve (matrix, labels).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm, labels


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def precision_recall_f1(y_true, y_pred, labels=None):
    """
    Tinh precision/recall/F1 cho tung lop tu confusion matrix, kem macro-avg.
    Tra ve dict:
        {
          'per_class': {label: {precision, recall, f1, support}},
          'macro': {precision, recall, f1},
          'accuracy': ...
        }
    """
    cm, labels = confusion_matrix(y_true, y_pred, labels)
    per_class = {}
    precisions, recalls, f1s = [], [], []
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        support = int(cm[i, :].sum())
        per_class[_key(lab)] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    macro = {
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "f1": round(float(np.mean(f1s)), 4),
    }
    return {
        "per_class": per_class,
        "macro": macro,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
    }


def classification_report(y_true, y_pred, labels=None):
    """Alias de doc bao cao (giong tinh than sklearn nhung TU CAI)."""
    return precision_recall_f1(y_true, y_pred, labels)


def far_frr(y_true, y_pred, unknown_label=-1):
    """
    Danh gia bai toan tu choi nguoi la.

        FAR = so anh unknown bi nhan nham thanh known / tong anh unknown
        FRR = so anh known bi tu choi nham thanh unknown / tong anh known
        known_recall   = ty le anh known duoc gan dung danh tinh (dung ca ID)
        unknown_recall = ty le anh unknown duoc bao dung la unknown

    y_true, y_pred: mang nhan (unknown_label = -1 cho nguoi la).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    is_unknown_true = (y_true == unknown_label)
    is_unknown_pred = (y_pred == unknown_label)

    n_unknown = int(is_unknown_true.sum())
    n_known = int((~is_unknown_true).sum())

    # FAR: unknown that nhung bi doan la known
    far = float((is_unknown_true & ~is_unknown_pred).sum() / n_unknown) if n_unknown else 0.0
    # FRR: known that nhung bi doan la unknown
    frr = float((~is_unknown_true & is_unknown_pred).sum() / n_known) if n_known else 0.0

    unknown_recall = float((is_unknown_true & is_unknown_pred).sum() / n_unknown) if n_unknown else 0.0
    # known_recall: known that + doan dung DANH TINH (khong chi la "known")
    known_correct = int((~is_unknown_true & (y_true == y_pred)).sum())
    known_recall = float(known_correct / n_known) if n_known else 0.0

    return {
        "FAR": round(far, 4),
        "FRR": round(frr, 4),
        "known_recall": round(known_recall, 4),
        "unknown_recall": round(unknown_recall, 4),
        "n_known": n_known,
        "n_unknown": n_unknown,
    }


def _key(lab):
    """Chuyen nhan ve chuoi de lam khoa dict/JSON."""
    try:
        return int(lab)
    except (TypeError, ValueError):
        return str(lab)
