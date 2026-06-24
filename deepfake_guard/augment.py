"""对抗增强(KYC 攻击模拟)+ build_transforms。

从 train.py 抽出既有增强,新增 6 种生产攻击模拟。各 <5ms,概率独立施加。
"""
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 各强度档的概率倍率
_STRENGTH_PROB = {'light': 0.15, 'standard': 0.3, 'heavy': 0.5}


class RandomJPEGCompress:
    """随机 JPEG 重压缩(Q∈[q_lo,q_high]),模拟再分发/指纹洗除。"""

    def __init__(self, q_range=(20, 100), p=1.0):
        self.q_range = q_range
        self.p = p

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        q = np.random.randint(self.q_range[0], self.q_range[1] + 1)
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(arr)


class SocialMediaReencode:
    """社交平台再编码:缩到 720/1080 + JPEG Q70-85(可两轮)。"""

    def __init__(self, p=0.3, max_side=(720, 1080)):
        self.p = p
        self.max_side = max_side

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        w, h = img.size
        target = np.random.choice(self.max_side)
        if max(w, h) > target:
            s = target / max(w, h)
            img = img.resize((max(8, int(w * s)), max(8, int(h * s))))
        arr = np.array(img)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        q = np.random.randint(70, 86)
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return img


class ScreenRecaptureBlur:
    """屏幕翻拍攻击:高斯模糊 + gamma/亮度抖动。"""

    def __init__(self, p=0.3, sigma=(0.5, 1.5)):
        self.p = p
        self.sigma = sigma

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        arr = np.array(img).astype(np.float32)
        k = int(np.random.choice([3, 5]))
        arr = cv2.GaussianBlur(arr, (k, k), np.random.uniform(*self.sigma))
        gamma = np.random.uniform(0.85, 1.15)
        arr = np.clip(arr * gamma + np.random.uniform(-10, 10), 0, 255)
        return Image.fromarray(arr.astype(np.uint8))


class RandomGaussianNoise:
    """高斯噪声,掩盖 PRNU/传感器指纹。"""

    def __init__(self, p=0.3, sigma=(1, 8)):
        self.p = p
        self.sigma = sigma

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        arr = np.array(img).astype(np.float32)
        s = np.random.uniform(*self.sigma)
        arr = arr + np.random.randn(*arr.shape) * s
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class DownsampleUpsampleChain:
    """缩放往返链:1-2 轮 downscale 再回放,洗除高频指纹。"""

    def __init__(self, p=0.3, scale=(0.3, 0.7)):
        self.p = p
        self.scale = scale

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        w, h = img.size
        for _ in range(np.random.randint(1, 3)):
            s = np.random.uniform(*self.scale)
            img = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.BILINEAR)
            img = img.resize((w, h), Image.BILINEAR)
        return img


class GammaContrastJitter:
    """gamma/对比度抖动,模拟色彩管线差异。"""

    def __init__(self, p=0.3, gamma=(0.7, 1.4), contrast=(0.8, 1.2)):
        self.p = p
        self.gamma = gamma
        self.contrast = contrast

    def __call__(self, img):
        if np.random.rand() > self.p:
            return img
        arr = np.array(img).astype(np.float32) / 255.0
        gamma = np.random.uniform(*self.gamma)
        arr = np.clip(arr ** gamma, 0, 1)
        c = np.random.uniform(*self.contrast)
        arr = np.clip((arr - 0.5) * c + 0.5, 0, 1)
        return Image.fromarray((arr * 255).astype(np.uint8))


def build_transforms(train=True, img_size=IMG_SIZE, aug_strength='standard', kyc=True):
    """构建变换。kyc=True 加入对抗增强。"""
    p = _STRENGTH_PROB.get(aug_strength, 0.3)
    ops = []
    if train:
        ops += [
            DownsampleUpsampleChain(p=p) if kyc else None,
            SocialMediaReencode(p=p) if kyc else None,
            ScreenRecaptureBlur(p=p) if kyc else None,
            RandomGaussianNoise(p=p) if kyc else None,
            GammaContrastJitter(p=p) if kyc else None,
            RandomJPEGCompress(q_range=(20, 100), p=p),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.RandomRotation(10),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ]
        ops = [o for o in ops if o is not None]
    else:
        ops += [transforms.Resize(256), transforms.CenterCrop(img_size)]
    ops += [transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)
