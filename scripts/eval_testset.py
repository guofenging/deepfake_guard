"""在本地留出测试集 data_mixed/test/ 上评估跨生成器泛化。

布局:
  data_mixed/test/<gen>/fake/...   (每生成器独立测试图)
  data_mixed/test/real/...         (real 锚点)

real 与每个生成器的 fake 配对,报告各生成器 AUC/ACC/EER + 整体 OOD。

用法:
  python eval_testset.py --weights checkpoints_mixed/deepfake_best.pth --test-root data_mixed/test
  python eval_testset.py --weights checkpoints/deepfake_best.pth   # 对比:单 Midjourney 权重
"""
import os
import glob
import argparse
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

import os as _os, sys as _s; _s.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from deepfake_guard import DeepfakeDetector as detect


def load_bgr(path, size=512):
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > size:
        s = size / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    return bgr


def probs_for(det, paths):
    probs = []
    for p in paths:
        bgr = load_bgr(p)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        prob, _ = det._deep_forward(bgr, gray, [])
        probs.append(prob)
    return np.array(probs)


def metrics(probs, labels):
    if len(set(labels.tolist())) < 2:
        return float('nan'), float('nan'), float('nan')
    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, (probs >= 0.5).astype(int))
    fpr, tpr, _ = roc_curve(labels, probs)
    eer = fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))]
    return auc, acc, eer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--test-root', default='data_mixed/test')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    det = detect(weights_path=args.weights, device=args.device, two_crop=False)

    real_paths = sorted(glob.glob(os.path.join(args.test_root, 'real', '*.jpg')))
    print(f"real 测试图: {len(real_paths)}")
    real_probs = probs_for(det, real_paths)
    real_labels = np.zeros(len(real_probs))
    print(f"real prob 均值={real_probs.mean():.3f}")

    gen_dirs = sorted([d for d in os.listdir(args.test_root)
                       if os.path.isdir(os.path.join(args.test_root, d)) and d != 'real'])
    print(f"\n=== 留出测试集评估: {args.weights} ===")
    print(f"{'生成器':<12}{'n_fake':>7}{'AUC':>9}{'ACC':>9}{'EER':>9}{'fake均值':>10}")

    all_probs = list(real_probs)
    all_labels = list(real_labels)
    for gen in gen_dirs:
        fpaths = sorted(glob.glob(os.path.join(args.test_root, gen, 'fake', '*.jpg')))
        if not fpaths:
            continue
        fp = probs_for(det, fpaths)
        probs = np.concatenate([real_probs, fp])
        labels = np.concatenate([real_labels, np.ones(len(fp))])
        auc, acc, eer = metrics(probs, labels)
        print(f"{gen:<12}{len(fp):>7}{auc:>9.4f}{acc:>9.4f}{eer:>9.4f}{fp.mean():>10.3f}")
        all_probs.extend(fp.tolist())
        all_labels.extend([1] * len(fp))

    probs = np.array(all_probs)
    labels = np.array(all_labels)
    auc, acc, eer = metrics(probs, labels)
    print("-" * 56)
    print(f"{'整体OOD':<12}{int(labels.sum()):>7}{auc:>9.4f}{acc:>9.4f}{eer:>9.4f}"
          f"{probs[labels==1].mean():>10.3f}")
    print(f"(real={int((labels==0).sum())} fake={int(labels.sum())})")


if __name__ == '__main__':
    main()
