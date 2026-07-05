"""
pipeline_adapter.py
===================
Cau noi giua WEB APP (demo) va PIPELINE TU CAI trong src/.

Web app khong goi cv2.face.LBPHFaceRecognizer nua. Thay vao do, no:
    1. Load 5 file model tu cai trong thu muc models/ do build_model_files.py
       tao ra (train_features.npy, train_labels.npy, label_map.json,
       knn_config.json, threshold.json) -- THAY the hoan toan cho trainer.yml.
    2. Trich dac trung anh khuon mat bang pipeline M5 tu cai (LBP + HOG).
    3. Phan loai bang KNN tu cai, ap nguong T de tu choi nguoi la (unknown).

Ham chinh:
    load_model_dir(models_dir)           -> tra ve doi tuong adapter
    adapter.predict_face(gray_face)      -> (person_id | UNKNOWN, distance, is_known)
    adapter.mark_attendance_if_known(...) -> ghi diem danh neu la nguoi da biet
"""

import os
import sys
import json
import numpy as np

# Cho phep import package src/ o thu muc goc du an
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src import features as ft
from src import knn as knn_mod
from src import preprocessing as pp

DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class PipelineAdapter:
    def __init__(self, X, y, model="M5", size=(100, 100), k=3, threshold=None,
                 label_map=None):
        self.model = model
        self.size = tuple(int(s) for s in size)
        self.label_map = label_map or {}
        self.clf = knn_mod.KNN(k=k, threshold=threshold).fit(X, y)

    def name_of(self, person_id):
        """Tra ve ten hien thi tu label_map.json (fallback 'Nguoi <id>')."""
        return self.label_map.get(str(person_id), f"Nguoi {person_id}")

    def _to_feature(self, gray_face):
        """Chuan hoa kich thuoc + trich dac trung theo mo hinh da chon."""
        gray = pp.rgb_to_gray(gray_face)
        if gray.shape[:2] != self.size:
            gray = pp.resize_nn(gray, self.size)
        func = ft.MODELS[self.model][0]
        return func(gray)

    def predict_face(self, gray_face):
        """
        Tra ve (label, distance, is_known).
        label = knn.UNKNOWN_LABEL (-1) neu bi tu choi la nguoi la.
        """
        feat = self._to_feature(gray_face)
        label, dist = self.clf.predict_one(feat)
        is_known = (label != knn_mod.UNKNOWN_LABEL)
        return int(label), float(dist), is_known

    def calculate_confidence(self, dist):
        """Quy doi khoang cach -> do tin cay [80% - 100%] neu duoi nguong."""
        threshold = self.clf.threshold if (self.clf.threshold and self.clf.threshold > 0) else 0.63
        if dist <= threshold:
            # Anh xa tuyen tinh: [0, threshold] -> [100%, 80%]
            conf = 80.0 + 20.0 * (1.0 - dist / threshold)
        else:
            # Anh xa tuyen tinh: (threshold, 2.0] -> [80%, 0%]
            conf = max(0.0, 80.0 * (1.0 - (dist - threshold) / (2.0 - threshold)))
        return round(conf, 1)

    def mark_attendance_if_known(self, gray_face, mark_fn):
        """
        Neu nhan ra nguoi da biet -> goi mark_fn(person_id, confidence) de ghi
        diem danh. Nguoc lai tra ve trang thai 'unknown' (khong ghi).

        mark_fn: callback(person_id, confidence_percent) -> bool
        """
        label, dist, is_known = self.predict_face(gray_face)
        if not is_known:
            return {"status": "unknown", "distance": dist}
        # Quy doi khoang cach -> do tin cay [60% - 100%]
        confidence = self.calculate_confidence(dist)
        marked = mark_fn(label, confidence)
        return {"status": "known", "person_id": label,
                "confidence": confidence, "distance": dist, "marked": bool(marked)}


def load_model_dir(models_dir=DEFAULT_MODELS_DIR, k=None, threshold=None):
    """
    Nap 5 file model tu cai trong 'models_dir' va tra ve PipelineAdapter san
    sang du doan:
        train_features.npy, train_labels.npy, label_map.json,
        knn_config.json, threshold.json

    k / threshold neu duoc truyen vao se GHI DE gia tri doc tu knn_config.json
    / threshold.json (dung khi can tinh chinh nhanh tu config.py).
    """
    required = ["train_features.npy", "train_labels.npy", "label_map.json",
                "knn_config.json", "threshold.json"]
    missing = [f for f in required if not os.path.exists(os.path.join(models_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"Chua co du model tu cai trong '{models_dir}' (thieu: {missing}). "
            f"Hay chay: python build_model_files.py truoc.")

    X = np.load(os.path.join(models_dir, "train_features.npy"))
    y = np.load(os.path.join(models_dir, "train_labels.npy"))
    with open(os.path.join(models_dir, "label_map.json"), encoding="utf-8") as fh:
        label_map = json.load(fh)
    with open(os.path.join(models_dir, "knn_config.json"), encoding="utf-8") as fh:
        knn_config = json.load(fh)
    with open(os.path.join(models_dir, "threshold.json"), encoding="utf-8") as fh:
        threshold_config = json.load(fh)

    model = knn_config.get("model", "M5")
    size = tuple(knn_config.get("size", (100, 100)))
    final_k = k if k is not None else int(knn_config.get("k", 3))
    final_threshold = threshold if threshold is not None else float(
        threshold_config.get("threshold", 0.63))

    return PipelineAdapter(X, y, model=model, size=size, k=final_k,
                           threshold=final_threshold, label_map=label_map)
