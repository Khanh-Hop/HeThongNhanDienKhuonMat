"""
knn.py
======
Bo phan loai K-Nearest Neighbors TU CAI DAT bang NumPy, kem co che TU CHOI
NGUOI LA (unknown rejection) bang nguong khoang cach T.

    - euclidean_distances : ma tran khoang cach Euclidean
    - majority_vote       : bo phieu da so co uu tien lang gieng gan hon
    - KNN                  : lop phan loai (fit / predict)

Khong dung sklearn.neighbors.KNeighborsClassifier hay sklearn.svm.
"""

import numpy as np

UNKNOWN_LABEL = -1  # nhan quy uoc cho "nguoi la"


def euclidean_distances(X, sample):
    """Khoang cach Euclidean tu 1 vector 'sample' toi tung dong cua X."""
    diff = X - sample
    return np.sqrt((diff ** 2).sum(axis=1))


def majority_vote(labels, distances):
    """
    Bo phieu da so trong k lang gieng. Neu hoa phieu, uu tien lop co tong
    khoang cach nho hon (gan hon).
    """
    labels = np.asarray(labels)
    votes = {}
    for lab, d in zip(labels, distances):
        if lab not in votes:
            votes[lab] = [0, 0.0]
        votes[lab][0] += 1
        votes[lab][1] += d
    # Sap xep: nhieu phieu nhat, roi tong khoang cach nho nhat
    best = sorted(votes.items(), key=lambda kv: (-kv[1][0], kv[1][1]))[0]
    return best[0]


class KNN:
    """
    K-Nearest Neighbors tu cai.

    threshold (T): neu khoang cach trung binh toi k lang gieng gan nhat > T
    thi tra ve UNKNOWN_LABEL (tu choi nguoi la). Neu threshold=None thi luon
    gan vao mot danh tinh da biet.
    """

    def __init__(self, k=3, threshold=None):
        self.k = k
        self.threshold = threshold
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.y_train = np.asarray(y_train)
        return self

    def predict_one(self, sample):
        """Du doan 1 mau. Tra ve (nhan, khoang_cach_trung_binh_k_lang_gieng)."""
        dists = euclidean_distances(self.X_train, np.asarray(sample, dtype=np.float64))
        idx = np.argsort(dists)[:self.k]
        knn_dists = dists[idx]
        mean_dist = float(knn_dists.mean())
        if self.threshold is not None and mean_dist > self.threshold:
            return UNKNOWN_LABEL, mean_dist
        pred = majority_vote(self.y_train[idx], knn_dists)
        return pred, mean_dist

    def predict(self, X):
        """Du doan cho nhieu mau. Tra ve (mang nhan, mang khoang cach)."""
        X = np.asarray(X, dtype=np.float64)
        preds, dists = [], []
        for sample in X:
            p, d = self.predict_one(sample)
            preds.append(p)
            dists.append(d)
        return np.array(preds), np.array(dists)

    def decision_distances(self, X):
        """
        Chi tra ve khoang cach trung binh toi k lang gieng gan nhat (khong
        ap nguong). Dung de quet nguong T trong bai toan unknown detection.
        """
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros(len(X))
        for i, sample in enumerate(X):
            dists = euclidean_distances(self.X_train, sample)
            idx = np.argsort(dists)[:self.k]
            out[i] = dists[idx].mean()
        return out
