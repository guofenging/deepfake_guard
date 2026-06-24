"""通用工具:图像 IO/缩放、DCT/FFT、高频能量比、设备选择、sigmoid 等。"""
import os
import numpy as np
import cv2

try:
    import torch
except Exception:  # pragma: no cover - torch 在环境内,兜底
    torch = None


IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


# ----------------------------- 图像 IO -----------------------------
def load_image(path, max_size=512):
    """读取图片,返回 (bgr, gray)。
    若长边超过 max_size 则等比缩放以加快处理(对齐 test_prnu 的做法)。
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"无法读取图片: {path}")
    h, w = bgr.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr, gray


def iter_images(folder):
    """递归遍历文件夹中的图片路径。"""
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                yield os.path.join(root, f)


def to_uint8(x):
    """float 数组裁剪到 [0,255] 并转 uint8。"""
    return np.clip(x, 0, 255).astype(np.uint8)


# ----------------------------- DSP -----------------------------
def extract_noise_residual(gray, method='gaussian'):
    """提取噪声残差(零均值化)。迁移自 test_prnu.extract_noise_residual。"""
    g = gray.astype(np.float32)
    if method == 'gaussian':
        denoised = cv2.GaussianBlur(g, (5, 5), 1.5)
    elif method == 'median':
        denoised = cv2.medianBlur(to_uint8(g), 5).astype(np.float32)
    elif method == 'bilateral':
        denoised = cv2.bilateralFilter(to_uint8(g), 9, 75, 75).astype(np.float32)
    else:
        denoised = cv2.GaussianBlur(g, (5, 5), 1.5)
    r = g - denoised
    return r - r.mean()


def fft_mag(gray, crop_square=True):
    """二维 FFT,返回 (log_magnitude_shifted, fshift)。
    crop_square: 取中心方形区域避免非 2 幅造成的拉伸。"""
    g = gray.astype(np.float32)
    h, w = g.shape
    if crop_square:
        s = min(h, w)
        cy, cx = h // 2, w // 2
        g = g[cy - s // 2:cy + s // 2, cx - s // 2:cx + s // 2]
    f = np.fft.fft2(g)
    fshift = np.fft.fftshift(f)
    mag = np.log(np.abs(fshift) + 1.0)
    return mag, fshift


def radial_profile(mag_shifted):
    """计算径向平均幅度谱 P(r)。"""
    h, w = mag_shifted.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(np.int32)
    rmax = r.max()
    prof = np.bincount(r.ravel(), mag_shifted.ravel()) / np.bincount(r.ravel())
    return prof[:rmax + 1]


def high_freq_energy_ratio(mag_shifted, r_frac=0.25):
    """高频能量占比(半径 > r_frac * Nyquist)。"""
    h, w = mag_shifted.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    rmax = r.max()
    total = mag_shifted.sum() + 1e-10
    high = mag_shifted[r > r_frac * rmax].sum()
    return float(high / total)


def dct2(block):
    """二维 DCT。"""
    return cv2.dct(block.astype(np.float32))


# ----------------------------- 数学 -----------------------------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def safe_corr(a, b):
    """皮尔逊相关,带兜底。"""
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())) + 1e-10
    return float((a * b).sum() / denom)


# ----------------------------- 设备 -----------------------------
def select_device(requested=None):
    """cuda -> mps -> cpu。本机 MPS 不可用,默认 CPU。"""
    if torch is None:
        return None
    if requested:
        if requested == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        if requested == 'mps' and getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
            return torch.device('mps')
        if requested == 'cpu':
            return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
