"""混合多生成器数据准备:从 6 个生成器 + bm-real 抽样,按生成器切 train/test。

布局:
  data_mixed/train/{real,fake}/...   (训练用,所有生成器混合到 fake)
  data_mixed/test/<gen>/{real,fake}/...  (按生成器分的 OOD 测试集)

这样 test 下每个生成器目录可独立评估跨生成器泛化,且训练集不含测试图(无泄漏)。

用法:
  python prepare_mixed.py --per-gen 500 --n-real 1500 --test-frac 0.2
"""
import io
import os
import argparse
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
import cv2

REAL_REPO = 'bitmind/bm-real'
GEN_REPOS = {
    'Midjourney': 'bitmind/GenImage_MidJourney',
    'BigGAN': 'bitmind/GenImage_BigGAN',
    'ADM': 'bitmind/GenImage_ADM',
    'glide': 'bitmind/GenImage_glide',
    'wukong': 'bitmind/GenImage_wukong',
    'VQDM': 'bitmind/GenImage_VQDM',
}


def list_shards(repo):
    return sorted([f for f in HfApi().list_repo_files(repo, repo_type='dataset')
                   if f.endswith('.parquet')])


def decode_n(repo, n, size=512):
    """从 repo 顺序解码前 n 张图(去重失败解码),返回 BGR list。"""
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


def save_split(bgrs, out_dir, prefix, test_frac, rng):
    """把 BGR list 按 test_frac 切成 train/test,落盘 jpg。返回 (n_train, n_test)。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(bgrs)))
    rng.shuffle(idx)
    n_test = int(len(bgrs) * test_frac)
    test_idx = set(idx[:n_test])
    ntr = nte = 0
    for i, bgr in enumerate(bgrs):
        sub = 'test' if i in test_idx else 'train'
        p = out_dir.parent.parent / sub / out_dir.parent.name / out_dir.name \
            / f"{prefix}_{i:05d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            if sub == 'test':
                nte += 1
            else:
                ntr += 1
    return ntr, nte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-gen', type=int, default=500, help='每个生成器抽样假图数')
    ap.add_argument('--n-real', type=int, default=1500)
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--out', default='./data_mixed')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    out = Path(args.out)
    train_fake_dir = out / 'train' / 'fake'
    train_fake_dir.mkdir(parents=True, exist_ok=True)

    total_fake_tr = total_fake_te = 0
    # 每个生成器抽样并按生成器切分,train 部分并入 train/fake,test 部分存 test/<gen>/fake
    for name, repo in GEN_REPOS.items():
        need = args.per_gen
        print(f"[{name}] 抽样 {need} <- {repo} ...")
        bgrs = decode_n(repo, need, args.size)
        print(f"  解码 {len(bgrs)} 张,切分落盘 ...")
        # 按索引切分:test 部分存 test/<gen>/fake,train 部分存 train/fake(共享目录)
        idx = list(range(len(bgrs)))
        rng.shuffle(idx)
        n_test = int(len(bgrs) * args.test_frac)
        test_idx = set(idx[:n_test])
        ntr = nte = 0
        for i, bgr in enumerate(bgrs):
            if i in test_idx:
                p = out / 'test' / name / 'fake' / f"{name}_{i:05d}.jpg"
            else:
                p = train_fake_dir / f"{name}_{i:05d}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                if i in test_idx:
                    nte += 1
                else:
                    ntr += 1
        total_fake_tr += ntr
        total_fake_te += nte
        print(f"  {name}: train={ntr} test={nte}")

    # real:抽样后同样切分,train/real + test/real(共享,作为所有生成器 test 的 real 锚点)
    print(f"[real] 抽样 {args.n_real} <- {REAL_REPO} ...")
    real_bgr = decode_n(REAL_REPO, args.n_real, args.size)
    idx = list(range(len(real_bgr)))
    rng.shuffle(idx)
    n_test = int(len(real_bgr) * args.test_frac)
    test_idx = set(idx[:n_test])
    rtr = rte = 0
    for i, bgr in enumerate(real_bgr):
        if i in test_idx:
            p = out / 'test' / 'real' / f"real_{i:05d}.jpg"
        else:
            p = out / 'train' / 'real' / f"real_{i:05d}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        if cv2.imwrite(str(p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            if i in test_idx:
                rte += 1
            else:
                rtr += 1
    print(f"real: train={rtr} test={rte}")

    print(f"\n完成: fake train={total_fake_tr} test={total_fake_te} | "
          f"real train={rtr} test={rte}")
    print(f"训练集: {out}/train/{{real,fake}}/  (fake 为 6 生成器混合)")
    print(f"测试集: {out}/test/{{<gen>/fake, real}}/")


if __name__ == '__main__':
    main()
