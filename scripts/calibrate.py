"""取证先验校准:在真实人脸集上统计 8 特征经验 (mu, sigma),写 JSON。

修复手设先验导致真实图评分漂移到 0.5 的问题(真实图 z 应零均值)。

用法:
  python calibrate.py --real-dir data_kyc/train/real --n 2000 \
      --out deepfake_guard/forensic_priors_calibrated.json
"""
import os
import sys
import json
import argparse
import numpy as np

import os as _os, sys as _s; _s.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from deepfake_guard.forensic import ForensicDetector, FEATURE_PRIORS
from deepfake_guard.face import FaceFinder
from deepfake_guard.utils import load_image, iter_images


def calibrate_priors(real_paths, max_size=512, n=2000, seed=0, backend='yunet'):
    """在真实人脸集上算每特征经验 (mu, sigma)。"""
    fd = ForensicDetector(max_size)
    ff = FaceFinder(backend=backend)
    rng = np.random.RandomState(seed)
    paths = list(real_paths)
    rng.shuffle(paths)
    paths = paths[:n]

    raws = {k: [] for k in FEATURE_PRIORS.keys()}
    logits = []
    done = 0
    for p in paths:
        try:
            bgr, gray = load_image(p, max_size)
        except Exception:
            continue
        faces = ff.detect(bgr)
        r = fd._compute_raws(bgr, gray, faces)
        for k, v in r.items():
            if v is not None:
                raws[k].append(float(v))
        # 用当前(未偏移)先验算 logit,记录真实图均值供 analyze 偏移
        fr = fd.analyze(bgr, gray, faces=faces)
        logits.append(fr['logit'])
        done += 1
        if done % 200 == 0:
            print(f"  已处理 {done}/{len(paths)}")

    out = {}
    print(f"\n=== 校准结果(真实人脸 {done} 张)===")
    print(f"{'特征':<5}{'mu(校准)':>12}{'sigma(校准)':>14}{'mu(手设)':>12}{'n':>7}")
    for k in FEATURE_PRIORS.keys():
        vals = raws[k]
        if vals:
            mu = float(np.mean(vals))
            sigma = float(np.std(vals)) + 1e-4
        else:
            mu = FEATURE_PRIORS[k]['mu']
            sigma = FEATURE_PRIORS[k]['sigma']
        out[k] = {'mu': mu, 'sigma': sigma}
        print(f"{k:<5}{mu:>12.4f}{sigma:>14.4f}{FEATURE_PRIORS[k]['mu']:>12.4f}{len(vals):>7}")
    if logits:
        out['_real_logit_mean'] = float(np.mean(logits))
        print(f"真实图平均 logit(偏移用): {out['_real_logit_mean']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-dir', required=True, help='真实人脸图目录')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--out', default='deepfake_guard/forensic_priors_calibrated.json')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--backend', default='yunet', choices=['yunet', 'haar'])
    args = ap.parse_args()

    paths = list(iter_images(args.real_dir))
    if not paths:
        print(f"未在 {args.real_dir} 找到图片", file=sys.stderr)
        sys.exit(1)
    print(f"校准源: {args.real_dir} ({len(paths)} 张,采样 {args.n}, backend={args.backend})")
    out = calibrate_priors(paths, n=args.n, seed=args.seed, backend=args.backend)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n已写入: {args.out}")
    print("下次 import forensic 时自动加载(覆盖手设先验)。")


if __name__ == '__main__':
    main()
