"""
visualization.py
================
Xuat anh trung gian cua pipeline va ve confusion matrix.

Chi dung matplotlib/PIL de LUU/HIEN THI (I/O hop le), khong dung thuat toan
hop den trong phan xu ly. Cac buoc xu ly deu goi ham tu cai trong src/.
"""

import os
import sys
import numpy as np
import matplotlib

# Chi ep backend Agg (chi luu file, khong hien thi) khi chay dang SCRIPT headless.
# Neu dang chay trong Jupyter notebook (da co ipykernel) thi GIU backend inline
# de plt.show() hien anh truc tiep trong notebook -> tranh canh bao
# "FigureCanvasAgg is non-interactive".
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from . import preprocessing as pp
from . import filters
from . import lbp as lbp_mod
from . import hog as hog_mod


def _save_gray(arr, path):
    """Luu mang 2D thanh anh xam. Tu dong scale ve 0-255 neu la float."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min()) * 255.0
    Image.fromarray(arr.astype(np.uint8)).save(path)


def export_pipeline_steps(gray_input, out_dir, params=None):
    """
    Chay toan bo pipeline tu cai tren mot anh va luu anh trung gian tung buoc:
        01_input, 02_grayscale, 03_hist_equalized, 04_gaussian,
        05_sobel_magnitude, 06_lbp_image, 07_hog_visualization
    Tra ve dict {ten_buoc: duong_dan}.
    """
    from . import features
    p = features._params(params)
    os.makedirs(out_dir, exist_ok=True)

    gray = pp.rgb_to_gray(gray_input)
    eq = pp.hist_equalize(gray)
    blurred = filters.gaussian_blur(eq, size=p["gauss_size"])
    _, _, mag, _ = filters.sobel_gradients(blurred)
    lbp_img = lbp_mod.lbp_image(eq)
    hog_vis = hog_mod.hog_visualization(blurred, cell_size=p["hog_cell"], bins=p["hog_bins"])

    steps = {
        "01_input": gray_input,
        "02_grayscale": gray,
        "03_hist_equalized": eq,
        "04_gaussian": blurred,
        "05_sobel_magnitude": mag,
        "06_lbp_image": lbp_img,
        "07_hog_visualization": hog_vis,
    }
    paths = {}
    for name, arr in steps.items():
        path = os.path.join(out_dir, f"{name}.jpg")
        if np.asarray(arr).ndim == 3:
            Image.fromarray(np.asarray(arr).astype(np.uint8)).save(path)
        else:
            _save_gray(arr, path)
        paths[name] = path
    return paths


def plot_confusion_matrix(cm, labels, title, out_path):
    """Ve va luu confusion matrix bang matplotlib."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Du doan")
    ax.set_ylabel("Thuc te")
    ax.set_title(title)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_metric_bars(labels, values, title, ylabel, out_path):
    """Bieu do cot so sanh (vd accuracy/macro-F1 giua M1..M5)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color="#6366f1")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_image_sweep(images, titles, suptitle, out_path, comment=None):
    """
    Trinh bay SONG SONG ket qua anh cua mot phep khao sat tham so (Muc 4 rubric).
    images: list mang 2D. titles: nhan tung anh. comment: nhan xet (chu duoi hinh).
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(np.asarray(im), cmap="gray")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=12)
    if comment:
        fig.text(0.5, 0.02, comment, ha="center", va="bottom", fontsize=8, wrap=True)
        fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_line(x, series, title, xlabel, ylabel, out_path):
    """
    Bieu do duong cho khao sat tham so.
    series: dict {ten_duong: list_y}. x: list gia tri truc hoanh.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, ys in series.items():
        ax.plot(x, ys, marker="o", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
