"""跨生成器泛化测试:用 Midjourney 训练的权重,在其他生成器(BigGAN/ADM/glide/
wukong/VQDM/SDXL)上直接推理,验证是否过拟合到 Midjourney 特定指纹。

real 一律用 bitmind/bm-real(与训练同源,作为 in-distribution real 锚点)。
fake 来自各未见过的生成器(OOD fake)。

用法:
  python eval_cross_gen.py --weights checkpoints/deepfake_best.pth --per-gen 200
"""
import io
import os
import argparse
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import cv2

import os as _os, sys as _s; _s.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from deepfake_guard import DeepfakeDetector as detect
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

REAL_REPO = 'bitmind/bm-real'
# 未参与训练的生成器子集(Midjourney 是训练集,排除)
GEN_REPOS = {
    'BigGAN': 'bitmind/GenImage_BigGAN',
    'ADM': 'bitmind/GenImage_ADM',
    'glide': 'bitmind/GenImage_glide',
    'wukong': 'bitmind/GenImage_wukong',
    'VQDM': 'bitmind/GenImage_VQDM',
}


def list_shards(repo):
    return sorted([f for f in HfApi().list_repo_files(repo, repo_type='dataset')
                   if f.endswith('.parquet')])


def decode_first_n(repo, n, size=512):
    """从 repo 顺序解码前 n 张图,返回 BGR list。"""
    out = []
    for shard in list_shards(repo):
        if len(out) >= n:
            break
        p = hf_hub_download(repo, shard, repo_type='dataset')
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            if len(out) >= n:
                break
            col = pf.read_row_group(rg, columns=['image']).column('image').to_pylist()
            for item in col:
                if len(out) >= n:
                    break
                raw = item.get('bytes') if isinstance(item, dict) else None
                if not raw:
                    continue
                try:
                    img = Image.open(io.BytesIO(raw)).convert('RGB')
                except Exception:
                    continue
                w, h = img.size
                if min(w, h) > size:
                    s = size / min(w, h)
                    img = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
                out.append(np.array(img)[:, :, ::-1])
    return out


def probs_for(det, bgrs, two_crop=False):
    probs = []
    for bgr in bgrs:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        p, _ = det._deep_forward(bgr, gray, [])
        probs.append(p)
    return np.array(probs)


def metrics(probs, labels):
    auc = roc_auc_score(labels, probs)
    acc = accuracy_score(labels, (probs >= 0.5).astype(int))
    fpr, tpr, _ = roc_curve(labels, probs)
    eer = fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))]
    return auc, acc, eer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='checkpoints/deepfake_best.pth')
    ap.add_argument('--per-gen', type=int, default=200, help='每个生成器抽样假图数')
    ap.add_argument('--n-real', type=int, default=300, help='real 抽样数(共享)')
    ap.add_argument('--size', type=int, default=512)
    args = ap.parse_args()

    det = detect(weights_path=args.weights, device='cpu', two_crop=False)

    print(f"抽样 real <- {REAL_REPO} (n={args.n_real}) ...")
    real_bgr = decode_first_n(REAL_REPO, args.n_real, args.size)
    print(f"  real: {len(real_bgr)}")
    real_probs = probs_for(det, real_bgr)
    real_labels = np.zeros(len(real_probs))
    print(f"  real prob 均值={real_probs.mean():.3f}")

    # 各生成器单独评估(real vs 该生成器 fake)
    all_probs = list(real_probs)
    all_labels = list(real_labels)
    print("\n=== 跨生成器 OOD 评估(权重仅用 Midjourney 训练)===")
    print(f"{'生成器':<10}{'n_fake':>7}{'AUC':>9}{'ACC':>9}{'EER':>9}{'fake均值':>10}")
    for name, repo in GEN_REPOS.items():
        try:
            fakes = decode_first_n(repo, args.per_gen, args.size)
        except Exception as e:
            print(f"{name:<10}  FAIL: {type(e).__name__}: {str(e)[:80]}")
            continue
        if not fakes:
            print(f"{name:<10}  无数据")
            continue
        fp = probs_for(det, fakes)
        probs = np.concatenate([real_probs, fp])
        labels = np.concatenate([real_labels, np.ones(len(fp))])
        auc, acc, eer = metrics(probs, labels)
        print(f"{name:<10}{len(fp):>7}{auc:>9.4f}{acc:>9.4f}{eer:>9.4f}{fp.mean():>10.3f}")
        all_probs.extend(fp.tolist())
        all_labels.extend([1] * len(fp))

    # 整体 OOD(real vs 所有未见生成器)
    if all_labels.count(1) > 0:
        probs = np.array(all_probs)
        labels = np.array(all_labels)
        auc, acc, eer = metrics(probs, labels)
        print("-" * 54)
        print(f"{'整体OOD':<10}{int(labels.sum()):>7}{auc:>9.4f}{acc:>9.4f}{eer:>9.4f}"
              f"{probs[labels==1].mean():>10.3f}")
        print(f"(real={int((labels==0).sum())} fake={int(labels.sum())})")


if __name__ == '__main__':
    main()
