"""deepfake 检测器包:统一检测换脸/重演 与 AI 全合成图像(生产 KYC 防伪)。"""
from .forensic import ForensicDetector, standardize, FEATURE_PRIORS, FEATURE_WEIGHTS
from .model import DeepfakeNet, build_model
from .fusion import fuse, fuse_production
from .face import FaceFinder
from .decision import decide, STRICTNESS_PRESETS, RISK_LABELS
from .inference import DeepfakeDetector

__all__ = [
    'ForensicDetector', 'standardize', 'FEATURE_PRIORS', 'FEATURE_WEIGHTS',
    'DeepfakeNet', 'build_model', 'fuse', 'fuse_production', 'FaceFinder',
    'decide', 'STRICTNESS_PRESETS', 'RISK_LABELS', 'DeepfakeDetector',
]
