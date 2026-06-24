"""零训练取证分支:8 个伪造特征 + 固定先验融合。

特征:
  F1 面部边界噪声不一致(换脸,最强)
  F2 全图分块噪声方差 CV
  F3 FFT 频谱峰值 + 径向 ring_peakiness(AI 生成)
  F4 高频能量比 + 频谱斜率(AI 生成)
  F5 跨通道残差相关 PRNU(AI 生成,最强)
  F6 DCT 8x8 块网格伪影
  F7 色彩断层 + HSV-S 峰度
  F8 通道直方图总变分平滑度

每特征按手设 (mu, sigma) 标准化为 z,logit=Σ w_i z_i,forensic_score=sigmoid(logit)。
先验常数集中在下方 FEATURE_PRIORS / FEATURE_WEIGHTS 便于调参。
"""
import numpy as np
import cv2
from scipy import signal as scisignal
from scipy.ndimage import maximum_filter
from skimage import exposure

from .utils import (extract_noise_residual, fft_mag, radial_profile,
                    high_freq_energy_ratio, safe_corr, sigmoid, dct2)

# ----------------------------- 先验常数(可在 real/fake 样本上 sanity check 后调整) -----------------------------
# 每特征 (mu, sigma):自然图先验均值/标准差,z = (raw - mu) / sigma,方向:raw 越大越像伪造则正贡献
FEATURE_PRIORS = {
    'F1': dict(mu=0.25, sigma=0.35),   # 噪声不一致(对数方差差),自然图 ~0.1-0.3
    'F2': dict(mu=0.45, sigma=0.30),   # 分块方差 CV
    'F3': dict(mu=8.0, sigma=8.0),     # 频谱峰值数 + ring_peakiness 组合
    'F4': dict(mu=1.5, sigma=1.2),     # |slope+2| 高频斜率偏离
    'F5': dict(mu=0.45, sigma=0.25),   # 跨通道相关(自然图高,合成图低 → 取反)
    'F6': dict(mu=1.1, sigma=0.4),     # DCT 网格比
    'F7': dict(mu=0.05, sigma=0.05),   # 色彩断层 + S 峰度偏离
    'F8': dict(mu=0.0, sigma=1.0),     # 直方图 TV 的 z(已归一)
}
FEATURE_WEIGHTS = {
    'F1': 0.22, 'F2': 0.12, 'F3': 0.14, 'F4': 0.14,
    'F5': 0.16, 'F6': 0.10, 'F7': 0.07, 'F8': 0.05,
}

# 校准先验:若存在 forensic_priors_calibrated.json 则用经验 (mu,sigma) 覆盖手设值。
# 硬编码 FEATURE_PRIORS 作为兜底(仅取证路径零回归)。
import json as _json
import os as _os
_LOGIT_BIAS = [0.0]  # 真实图平均 logit 偏移,使真实图 score 偏低
_PRIORS_PATH = _os.path.join(_os.path.dirname(__file__), 'forensic_priors_calibrated.json')
if _os.path.exists(_PRIORS_PATH):
    try:
        with open(_PRIORS_PATH) as _f:
            _cal = _json.load(_f)
        for _k in list(FEATURE_PRIORS.keys()):
            if _k in _cal:
                FEATURE_PRIORS[_k] = dict(mu=float(_cal[_k]['mu']),
                                          sigma=float(_cal[_k]['sigma']))
        # 真实图平均 logit 偏移:使真实图 score 偏低(判为真),而非恒 0.5
        _LOGIT_BIAS[0] = float(_cal.get('_real_logit_mean', 0.0))
    except Exception:
        pass


def standardize(key, raw):
    """将单特征原始值标准化为 z。供 train.py 的辅助头复用。"""
    p = FEATURE_PRIORS[key]
    return (float(raw) - p['mu']) / (p['sigma'] + 1e-8)


class ForensicDetector:
    """零训练伪造取证检测器。"""

    def __init__(self, max_size=512):
        self.max_size = max_size

    # ---------- 基础:残差/频谱(复用 test_prnu) ----------
    def _spectrum(self, gray):
        mag, fshift = fft_mag(gray, crop_square=True)
        try:
            mag_eq = exposure.equalize_hist(mag)
        except Exception:
            mag_eq = mag
        return mag, fshift, mag_eq

    def _peak_count(self, mag_eq):
        h, w = mag_eq.shape
        cy, cx = h // 2, w // 2
        radius = min(h, w) // 6
        center = mag_eq[cy - radius:cy + radius, cx - radius:cx + radius]
        local_max = maximum_filter(center, size=3)
        peaks = (center == local_max) & (center > np.percentile(center, 90))
        return int(np.sum(peaks)), center

    # ---------- 特征 ----------
    def _feat_f1(self, residual, faces, shape):
        """面部边界噪声不一致。无人脸返回 None。"""
        if not faces:
            return None
        f = faces[0]
        box = (f['x'], f['y'], f['w'], f['h'])
        ex, ey, ew, eh = f['box_expanded']
        face_mask = np.zeros(shape, dtype=bool)
        face_mask[ey:ey + eh, ex:ex + ew] = True
        # 环形区:face 框外、扩展框内的接缝带
        ring = np.zeros(shape, dtype=bool)
        ring[ey:ey + eh, ex:ex + ew] = True
        ring[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = False
        vf = residual[face_mask]
        vr = residual[ring]
        if vf.size < 50 or vr.size < 50:
            return None
        lvl_face = np.log(np.var(vf) + 1e-6)
        lvl_ring = np.log(np.var(vr) + 1e-6)
        noise_inconsistency = abs(lvl_face - lvl_ring)
        # 接缝锐度:沿框边界的 |∇R| vs 内部
        gx = cv2.Sobel(residual, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(residual, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.abs(gx) + np.abs(gy)
        # 边界带(框外扩 4px)
        bx0 = max(0, box[0] - 4); by0 = max(0, box[1] - 4)
        bx1 = min(shape[1], box[0] + box[2] + 4); by1 = min(shape[0], box[1] + box[3] + 4)
        border = np.zeros(shape, dtype=bool)
        border[by0:by1, bx0:bx1] = True
        border[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] = False
        seam_contrast = float(grad[border].mean() / (grad[face_mask].mean() + 1e-6))
        return float(noise_inconsistency + 0.5 * max(0.0, seam_contrast - 1.0))

    def _feat_f2(self, residual):
        """分块噪声方差 CV + 异常区(迁移自 test_prnu.analyze_noise_consistency)。"""
        h, w = residual.shape
        region = 80
        step = region // 2
        vars_ = []
        for i in range(0, h - region + 1, step):
            for j in range(0, w - region + 1, step):
                vars_.append(np.var(residual[i:i + region, j:j + region]))
        if not vars_:
            return 0.0
        v = np.array(vars_)
        cv = np.std(v) / (np.mean(v) + 1e-10)
        return float(cv)

    def _feat_f3(self, mag_eq):
        """FFT 峰值数 + 径向 ring_peakiness。"""
        peak_count, _ = self._peak_count(mag_eq)
        prof = radial_profile(mag_eq)
        rmid = len(prof) // 2
        tail = prof[rmid:]
        if len(tail) < 5:
            ring_peakiness = 0.0
        else:
            ring_peakiness = float(tail.max() / (tail.mean() + 1e-8))
        return float(peak_count + 5.0 * max(0.0, ring_peakiness - 1.0))

    def _feat_f4(self, mag, fshift):
        """高频能量比 + 频谱斜率(自然图 ~ -2.0)。"""
        ratio = high_freq_energy_ratio(np.abs(fshift), r_frac=0.25)
        prof = radial_profile(np.abs(fshift))
        prof = prof[2:]  # 跳过直流
        r = np.arange(1, len(prof) + 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            lr, lp = np.log(r), np.log(prof + 1e-8)
        if len(lr) > 5:
            slope = float(np.polyfit(lr, lp, 1)[0])
        else:
            slope = -2.0
        slope_dev = abs(slope + 2.0)
        return float(slope_dev + 2.0 * max(0.0, ratio - 0.1))

    def _feat_f5(self, bgr):
        """跨通道残差相关(PRNU 风格)。自然图高相关,合成图低 → 取反为伪造信号。"""
        chans = cv2.split(bgr)
        resids = [extract_noise_residual(c) for c in chans]
        cc = [safe_corr(resids[i], resids[j]) for i, j in [(0, 1), (0, 2), (1, 2)]]
        cross_ch = float(np.mean(cc))
        # 取反:相关越低越可疑
        return float(max(0.0, 0.6 - cross_ch))

    def _feat_f6(self, gray):
        """DCT 8x8 块网格伪影:边界 AC / 内部 AC 比。"""
        g = gray.astype(np.float32)
        h, w = g.shape
        h8, w8 = (h // 8) * 8, (w // 8) * 8
        g = g[:h8, :w8]
        blocks = g.reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
        # 对每个 8x8 块做 DCT
        dcts = np.zeros_like(blocks)
        for i in range(blocks.shape[0]):
            for j in range(blocks.shape[1]):
                dcts[i, j] = dct2(blocks[i, j])
        ac = np.abs(dcts[:, :, 1:, :])  # 行 1..7
        boundary_ac = float(np.mean(ac[:, :, :, 0]))  # 列 0(水平边界频)
        ac2 = np.abs(dcts[:, :, :, 1:])
        interior_ac = float(np.mean(ac2[:, :, :, :]))
        return float(boundary_ac / (interior_ac + 1e-8))

    def _feat_f7(self, bgr):
        """色彩断层(迁移自 test_prnu.detect_color_banding)+ HSV-S 峰度偏离。"""
        banding = []
        for c in range(3):
            hist = cv2.calcHist([bgr], [c], None, [128], [0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-10)
            diff = np.abs(np.diff(hist))
            banding.append(np.sum(diff[diff > 0.005]) / (len(diff) + 1e-10))
        banding_score = float(np.mean(banding))
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1].astype(np.float64)
        s_kurt = float(((s - s.mean()) ** 4).mean() / (s.var() ** 2 + 1e-8))
        return float(banding_score + max(0.0, s_kurt - 3.0) * 0.01)

    def _feat_f8(self, bgr):
        """通道直方图总变分平滑度的 z(AI 图过平滑或过尖)。"""
        tvs = []
        for c in range(3):
            hist = cv2.calcHist([bgr], [c], None, [64], [0, 256]).flatten()
            hist = hist / (hist.sum() + 1e-10)
            tvs.append(np.sum(np.abs(np.diff(hist))))
        tv = float(np.mean(tvs))
        # 自然图经验 μ≈0.35, σ≈0.12
        return float((tv - 0.35) / 0.12)

    # ---------- 主入口 ----------
    def _compute_raws(self, bgr, gray, faces=None):
        """计算 8 个特征的原始值。供 analyze() 与 calibrate.py 复用。"""
        residual = extract_noise_residual(gray, method='gaussian')
        mag, fshift, mag_eq = self._spectrum(gray)
        shape = gray.shape
        return {
            'F1': self._feat_f1(residual, faces or [], shape),
            'F2': self._feat_f2(residual),
            'F3': self._feat_f3(mag_eq),
            'F4': self._feat_f4(mag, fshift),
            'F5': self._feat_f5(bgr),
            'F6': self._feat_f6(gray),
            'F7': self._feat_f7(bgr),
            'F8': self._feat_f8(bgr),
        }

    def analyze(self, bgr, gray, faces=None):
        raw = self._compute_raws(bgr, gray, faces)

        # 标准化 + 权重(F1 缺失则重归一化)
        weights = dict(FEATURE_WEIGHTS)
        if raw['F1'] is None:
            w1 = weights.pop('F1')
            # 把 F1 的权重按比例分给 F2、F5(噪声相关)
            weights['F2'] += w1 * 0.4
            weights['F5'] += w1 * 0.6
        z = {}
        contributions = {}
        logit = 0.0
        wsum = 0.0
        for k, w in weights.items():
            if raw[k] is None:
                continue
            z[k] = standardize(k, raw[k])
            # 截断极端 z 避免单特征主导
            zc = float(np.clip(z[k], -4.0, 4.0))
            logit += w * zc
            wsum += w
            contributions[k] = float(w * zc)
        if wsum > 0:
            logit /= wsum  # 归一化到有效权重
        # 减去真实图平均 logit 偏移:真实图 logit≈bias → 减后≈0... 不,
        # 我们要真实图 score 偏低,故减去一个正偏移使真实图 logit 落到负区。
        # bias = 真实图平均 logit(校准所得);真实图 logit≈bias,减 bias 后≈0,
        # 再额外下移 1.0 让真实图明显偏真(score≈0.27)。
        calibrated_logit = logit - _LOGIT_BIAS[0] - 1.0
        score = float(sigmoid(calibrated_logit))

        return {
            'score': score,
            'logit': float(logit),
            'features': {k: (None if v is None else float(v)) for k, v in raw.items()},
            'z': {k: (None if v is None else float(v)) for k, v in z.items()},
            'contributions': contributions,
            'weights_used': weights,
        }
