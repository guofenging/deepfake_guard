"""人脸定位:YuNet(高召回,默认)+ Haar(回退,零下载)。

YuNet:opencv zoo 的轻量 DNN 检测器,CPU ~10ms,召回远高于 Haar 级联。
若 onnx 不存在则回退 Haar(frontal+profile)。
"""
import os
import numpy as np
import cv2


def _yunet_path():
    """YuNet onnx 路径(随包分发或已下载)。"""
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, 'face_detection_yunet_2023mar.onnx')
    return cand if os.path.exists(cand) else None


def _haar_path():
    """返回 opencv 自带的 Haar 级联路径。"""
    data_dir = getattr(cv2.data, 'haarcascades', None) or getattr(cv2.data, 'dir', None)
    cand = os.path.join(data_dir, 'haarcascade_frontalface_alt2.xml') if data_dir else ''
    if cand and os.path.exists(cand):
        return cand
    for p in (
        '/usr/local/share/opencv4/haarcascades/haarcascade_frontalface_alt2.xml',
        '/opt/homebrew/share/opencv4/haarcascades/haarcascade_frontalface_alt2.xml',
    ):
        if os.path.exists(p):
            return p
    return cand


class FaceFinder:
    """人脸检测器。
    backend='yunet': YuNet DNN(高召回,默认,onnx 缺失则回退 haar)
    backend='haar':  Haar 级联(frontal+profile,零下载)
    """

    def __init__(self, backend='yunet', scale_factor=1.1, min_neighbors=5,
                 min_size=(60, 60), conf_threshold=0.4, nms_threshold=0.3):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self._yunet = None
        self._haar = cv2.CascadeClassifier(_haar_path())
        prof = os.path.join(cv2.data.haarcascades, 'haarcascade_profileface.xml')
        self._haar_profile = cv2.CascadeClassifier(prof) if os.path.exists(prof) else None

        if backend == 'yunet':
            p = _yunet_path()
            if p and hasattr(cv2, 'FaceDetectorYN_create'):
                try:
                    # 占位 size,实际 detect 时按图设置
                    self._yunet = cv2.FaceDetectorYN_create(p, '', (320, 320), 0.6, 0.3, 5000)
                except Exception:
                    self._yunet = None
        self.backend = 'yunet' if self._yunet is not None else 'haar'

    def detect(self, bgr):
        """返回 [{x,y,w,h,area,box_expanded}] 列表(按面积降序)。box_expanded 为 1.3x 扩展并裁到图内。"""
        h, w = bgr.shape[:2]
        boxes = []
        if self._yunet is not None:
            self._yunet.setInputSize((w, h))
            self._yunet.setScoreThreshold(self.conf_threshold)
            _, dets = self._yunet.detect(bgr)
            if dets is not None:
                for d in dets:
                    x, y, bw, bh = int(d[0]), int(d[1]), int(d[2]), int(d[3])
                    if bw > 0 and bh > 0:
                        boxes.append((x, y, bw, bh))
        if not boxes:
            # 回退 Haar(frontal + profile)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=self.scale_factor,
                                                minNeighbors=self.min_neighbors,
                                                minSize=self.min_size)
            boxes = [tuple(r) for r in rects]
            if not boxes and self._haar_profile is not None:
                for g in (gray, cv2.flip(gray, 1)):
                    pr = self._haar_profile.detectMultiScale(
                        g, scaleFactor=self.scale_factor,
                        minNeighbors=self.min_neighbors, minSize=self.min_size)
                    if len(pr):
                        boxes = [tuple(r) for r in pr]
                        break
        out = []
        for (x, y, bw, bh) in boxes:
            ex, ey, ew, eh = self._expand(x, y, bw, bh, w, h, ratio=1.3)
            out.append({'x': int(x), 'y': int(y), 'w': int(bw), 'h': int(bh),
                        'area': int(bw * bh),
                        'box_expanded': (int(ex), int(ey), int(ew), int(eh))})
        out.sort(key=lambda d: d['area'], reverse=True)
        return out

    @staticmethod
    def _expand(x, y, bw, bh, W, H, ratio=1.3):
        cx, cy = x + bw / 2.0, y + bh / 2.0
        ew, eh = bw * ratio, bh * ratio
        ex = max(0, int(cx - ew / 2))
        ey = max(0, int(cy - eh / 2))
        ex2 = min(W, int(cx + ew / 2))
        ey2 = min(H, int(cy + eh / 2))
        return ex, ey, ex2 - ex, ey2 - ey

    @staticmethod
    def face_mask(shape, box_expanded):
        ex, ey, ew, eh = box_expanded
        m = np.zeros(shape, dtype=np.uint8)
        m[ey:ey + eh, ex:ex + ew] = 1
        return m.astype(bool)

    @staticmethod
    def ring_mask(shape, box, box_expanded, ring_frac=0.3):
        """环形区:box 外、扩展框内的 annulus(接缝所在)。"""
        x, y, bw, bh = box
        ox, oy, ow, oh = FaceFinder._expand(x, y, bw, bh,
                                            shape[1], shape[0], ratio=1.0 + ring_frac)
        outer = np.zeros(shape, dtype=np.uint8)
        outer[oy:oy + oh, ox:ox + ow] = 1
        inner = np.zeros(shape, dtype=np.uint8)
        inner[y:y + bh, x:x + bw] = 1
        return (outer.astype(bool) & ~inner.astype(bool))
