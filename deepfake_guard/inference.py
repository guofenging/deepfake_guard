"""DeepfakeDetector:生产推理类(文件路径或 BGR 数组输入)。

供 scripts/detect.py(CLI)与 app/server.py(HTTP API)共用。
"""
import time
import numpy as np
import cv2

from .utils import load_image, extract_noise_residual, fft_mag, select_device, iter_images
from .face import FaceFinder
from .forensic import ForensicDetector
from .model import build_model
from .fusion import fuse
from .decision import decide


class DeepfakeDetector:
    """深度伪造照片检测器 - 统一检测换脸/重演 与 AI 全合成图像(KYC 生产级)。"""

    FEATURE_NAMES = {
        'F1': '面部边界噪声不一致', 'F2': '分块噪声方差CV',
        'F3': 'FFT频谱峰值', 'F4': '高频斜率偏离',
        'F5': '跨通道残差相关', 'F6': 'DCT块网格伪影',
        'F7': '色彩断层+饱和度', 'F8': '直方图平滑度',
    }

    def __init__(self, weights_path=None, device='cpu', max_size=512,
                 forensic_only=False, alpha=0.85, threshold=0.5,
                 two_crop=True, face_backend='yunet',
                 expect_face=True, preset='BALANCED', profile=False,
                 verbose=True):
        self.max_size = max_size
        self.forensic_only = forensic_only
        self.alpha = alpha
        self.threshold = threshold
        self.two_crop = two_crop and not forensic_only
        self.expect_face = expect_face
        self.preset = preset
        self.profile = profile
        self.verbose = verbose
        self.face_finder = FaceFinder(backend=face_backend)
        self.forensic = ForensicDetector(max_size=max_size)
        self.device = None
        self.model = None
        if weights_path and not forensic_only:
            import os
            if os.path.exists(weights_path):
                self.device = select_device(device)
                self.model = build_model(num_classes=1, pretrained=False, aux_head=False,
                                         heatmap=True, device=str(self.device))
                self.model.load_weights(weights_path, map_location=str(self.device))
                if self.verbose:
                    print(f"[deepfake_guard] 已加载权重: {weights_path} @ {self.device}")
            elif self.verbose:
                print(f"[deepfake_guard] 警告: 权重 {weights_path} 不存在,回退仅取证模式")
        if self.model is None and not forensic_only and self.verbose:
            print("[deepfake_guard] 未提供权重,启用仅取证模式(零训练)")

    # ---------- 深度模型推理 ----------
    def _freq_tensor(self, gray):
        import torch
        r = extract_noise_residual(gray, method='gaussian')
        mag, _ = fft_mag(r, crop_square=True)
        mag = cv2.resize(mag, (224, 224))
        mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
        return torch.from_numpy(mag.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    def _rgb_tensor(self, bgr_crop):
        import torch
        from torchvision import transforms
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        t = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        return t(rgb).unsqueeze(0)

    def _deep_forward(self, bgr, gray, faces):
        """返回 (deep_prob, heatmap)。whole + 可选 face crop 加权融合。"""
        import torch
        dev = self.device
        freq = self._freq_tensor(gray).to(dev)
        rgb = self._rgb_tensor(bgr).to(dev)
        with torch.no_grad():
            out = self.model(rgb, freq, return_heatmap=True)
            prob = float(torch.sigmoid(out['logit']).item())
            heat = out['heatmap'][0, 0].cpu().numpy()
        if self.two_crop and faces:
            f = faces[0]
            if 'box_expanded' in f:
                ex, ey, ew, eh = f['box_expanded']
            else:
                ex, ey, ew, eh = FaceFinder._expand(
                    f['x'], f['y'], f['w'], f['h'], bgr.shape[1], bgr.shape[0], 1.3)
            crop = bgr[ey:ey + eh, ex:ex + ew]
            if crop.size > 0:
                gcrop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                freq_c = self._freq_tensor(gcrop).to(dev)
                rgb_c = self._rgb_tensor(crop).to(dev)
                with torch.no_grad():
                    out_c = self.model(rgb_c, freq_c, return_heatmap=False)
                    prob_c = float(torch.sigmoid(out_c['logit']).item())
                prob = 0.4 * prob + 0.6 * prob_c
        return prob, heat

    # ---------- 主入口 ----------
    def detect(self, bgr, image_id=None):
        """对 BGR 数组推理,返回决策 dict。供 API/CLI 共用。"""
        t0 = time.time()
        h, w = bgr.shape[:2]
        if max(h, w) > self.max_size:
            sc = self.max_size / max(h, w)
            bgr = cv2.resize(bgr, (int(w * sc), int(h * sc)))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        ts = {}
        if self.profile:
            _t0 = time.time()
            faces = self.face_finder.detect(bgr)
            ts['face'] = (time.time() - _t0) * 1000
        else:
            faces = self.face_finder.detect(bgr)
        if self.verbose:
            print(f"检测到人脸: {len(faces)} 个")

        if self.profile:
            _t0 = time.time()
            fr = self.forensic.analyze(bgr, gray, faces=faces)
            ts['forensic'] = (time.time() - _t0) * 1000
        else:
            fr = self.forensic.analyze(bgr, gray, faces=faces)
        forensic_score = fr['score']

        deep_prob = None
        heatmap = None
        if self.model is not None:
            if self.profile:
                _t0 = time.time()
                deep_prob, heatmap = self._deep_forward(bgr, gray, faces)
                ts['deep'] = (time.time() - _t0) * 1000
            else:
                deep_prob, heatmap = self._deep_forward(bgr, gray, faces)

        result = fuse(forensic_score, deep_prob, alpha=self.alpha, threshold=self.threshold)
        dt = (time.time() - t0) * 1000

        dec = decide(forensic_score, deep_prob, faces_found=len(faces),
                     disagreement=result['disagreement'],
                     contributions=fr['contributions'],
                     expect_face=self.expect_face, preset=self.preset,
                     alpha=self.alpha, score=result['score'],
                     confidence=result['confidence'])

        out = {
            'image_id': image_id,
            'decision': dec['decision'],
            'is_fake': dec['decision'] == 'BLOCK',
            'confidence': round(result['confidence'], 4),
            'score': round(result['score'], 4),
            'risk_factors': dec['risk_factors'],
            'faces': [{'x': f['x'], 'y': f['y'], 'w': f['w'], 'h': f['h']} for f in faces],
            'latency_ms': round(dt, 1),
            'details': {
                'forensic_score': round(forensic_score, 4),
                'deep_prob': (None if deep_prob is None else round(deep_prob, 4)),
                'deep_used': self.model is not None,
                'fusion': {'alpha_used': round(result['alpha_used'], 3),
                           'disagreement': round(result['disagreement'], 4)},
                'threshold_used': dec['threshold_used'],
                'forensic_features': {k: (None if v is None else round(v, 4))
                                      for k, v in fr['features'].items()},
            },
        }
        if self.profile:
            out['profile'] = {k: round(v, 1) for k, v in ts.items()}
        return out

    def comprehensive_detection(self, image_path):
        """从文件路径推理(兼容旧接口)。"""
        bgr, _ = load_image(image_path, max_size=self.max_size)
        out = self.detect(bgr, image_id=image_path)
        return out

    def detect_folder(self, folder):
        results = []
        for p in iter_images(folder):
            try:
                results.append(self.comprehensive_detection(p))
            except Exception as e:
                print(f"处理 {p} 出错: {e}")
        return results
