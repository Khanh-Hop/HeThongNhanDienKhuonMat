"""
src - Thu vien thuat toan xu ly anh TU CAI DAT bang NumPy.

Toan bo cac thuat toan loi cua do an (grayscale, histogram equalization,
Gaussian filter, Sobel, LBP, HOG, KNN, metrics) deu duoc cai dat thu cong
trong package nay, KHONG goi cac API hop den nhu:
  - cv2.face.LBPHFaceRecognizer
  - cv2.HOGDescriptor / skimage.feature.hog
  - skimage.feature.local_binary_pattern
  - sklearn.neighbors.KNeighborsClassifier / sklearn.svm
  - sklearn.metrics.*

Muc dich: chung minh kien thuc Xu ly anh & Thi giac may tinh (bai tap lon).
"""

__all__ = [
    "preprocessing",
    "filters",
    "lbp",
    "hog",
    "knn",
    "metrics",
    "dataset",
    "features",
    "visualization",
]
