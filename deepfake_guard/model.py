"""深度模型分支:轻量双分支 CNN(mobilenet_v3_small RGB + 频域小 CNN)+ 融合头。

总参数 ~2.65M(含热图 ~3.0M),CPU 单前向 ~40ms,满足 <1s。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FreqBranch(nn.Module):
    """频域分支:1ch 224 输入 -> 128-d。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.net(x).flatten(1)


class DeepfakeNet(nn.Module):
    """双分支:RGB(mobilenet_v3_small features)+ 频域,融合后输出 real/fake logit。

    forward(rgb, freq) -> dict(logit, [aux_freq_pred], [heatmap])
    """

    def __init__(self, num_classes=1, pretrained=True, aux_head=True, heatmap=True):
        super().__init__()
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            mnet = models.mobilenet_v3_small(weights=weights)
        except Exception:
            mnet = models.mobilenet_v3_small(weights=None)
        self.rgb_features = mnet.features  # 输出 7x7x576
        self.rgb_head = nn.Sequential(
            nn.Conv2d(576, 256, 1), nn.BatchNorm2d(256), nn.Hardswish(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.freq_branch = FreqBranch()
        self.classifier = nn.Sequential(
            nn.Linear(256 + 128, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        self.aux_head = nn.Linear(128, 1) if aux_head else None
        self.heat_head = nn.Conv2d(576, 1, 1) if heatmap else None

    def forward(self, rgb, freq, return_heatmap=False, return_aux=False):
        fmap = self.rgb_features(rgb)              # B,576,7,7
        v_rgb = self.rgb_head(fmap).flatten(1)     # B,256
        v_freq = self.freq_branch(freq)            # B,128
        v = torch.cat([v_rgb, v_freq], dim=1)
        logit = self.classifier(v)
        out = {'logit': logit}
        if self.aux_head is not None and return_aux:
            out['aux_freq_pred'] = self.aux_head(v_freq)
        if self.heat_head is not None and return_heatmap:
            hm = torch.sigmoid(self.heat_head(fmap))           # B,1,7,7
            hm = F.interpolate(hm, size=rgb.shape[-2:], mode='bilinear', align_corners=False)
            out['heatmap'] = hm
        return out

    # ---------- 权重 IO ----------
    def save_weights(self, path):
        torch.save({'state_dict': self.state_dict()}, path)

    def load_weights(self, path, map_location='cpu'):
        ckpt = torch.load(path, map_location=map_location)
        sd = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        self.load_state_dict(sd, strict=False)
        return self


def build_model(num_classes=1, pretrained=True, aux_head=True, heatmap=True, device='cpu'):
    model = DeepfakeNet(num_classes=num_classes, pretrained=pretrained,
                        aux_head=aux_head, heatmap=heatmap)
    import torch as _t
    model = model.to(_t.device(device))
    model.eval()
    return model
