"""构建 KYC 生产数据集:真实人脸 + AI生成人脸 + 换脸 + 风景(全图绕过)。

布局(无泄漏,按源切分,eval_testset.py 直接消费):
  data_kyc/train/{real,fake}        # 训练(fake 为多源混合)
  data_kyc/test/{real, FLUX/fake, SDXL/fake, faceswap/fake, landscape/fake}

schema 感知:
  - struct{bytes,path}: ffhq/FLUX/SDXL/GenImage
  - 裸 binary:          face-swap
  - face-swap 用其自带 train/test parquet 分别填 train/test(零泄漏)

用法:
  python prepare_kyc.py --out ./data_kyc --test-frac 0.2 --size 512 --quality-jitter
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

# (source_name, repo, schema, train_n, test_n, role, split_filter)
# split_filter: face-swap 用自带 parquet 名区分;其余 None(按索引切)
SOURCES = [
    ('real',      'bitmind/ffhq',                                          'struct', 2200, 500, 'real',     None),
    ('realphoto', 'bitmind/bm-real',                                       'struct', 700,  200, 'real',     None),
    ('FLUX',      'bitmind/ffhq-256___FLUX.1-dev',                         'struct', 1400, 300, 'aigen',    None),
    ('SDXL',      'bitmind/celeb-a-hq___stable-diffusion-xl-base-1.0',     'struct', 1100, 300, 'aigen',    None),
    ('faceswap',  'bitmind/face-swap',                                     'raw',    1400, 300, 'faceswap', None),
    ('landscape', 'bitmind/GenImage_Midjourney',                           'struct', 900,  300, 'landscape',None),
]
# face-swap 自带 split: train 用 face_train, test 用 face_test
FACESWAP_SPLIT = {'train': 'data/face_train.parquet', 'test': 'data/face_test.parquet'}


def list_shards(repo):
    return sorted([f for f in HfApi().list_repo_files(repo, repo_type='dataset')
                   if f.endswith('.parquet')])


def decode_image_field(item):
    """统一处理两种 schema。返回 raw bytes 或 None。"""
    if isinstance(item, dict):
        return item.get('bytes')
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    return None


def decode_parquet(parquet_path, n, size, schema):
    """从单个 parquet 文件解码前 n 张图,返回 BGR list。"""
    out = []
    pf = pq.ParquetFile(parquet_path)
    for rg in range(pf.num_row_groups):
        if len(out) >= n:
            break
        col = pf.read_row_group(rg, columns=['image']).column('image').to_pylist()
        for item in col:
            if len(out) >= n:
                break
            raw = decode_image_field(item)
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


def decode_source(name, repo, schema, n, size, split):
    """对 face-swap 用其自带 split parquet;其余按索引从分片顺序取前 n。"""
    if name == 'faceswap':
        p = hf_hub_download(repo, FACESWAP_SPLIT[split], repo_type='dataset')
        return decode_parquet(p, n, size, schema)
    # 其余:按分片顺序取前 n(同一 repo 内 train/test 用不同索引段)
    out = []
    for shard in list_shards(repo):
        if len(out) >= n:
            break
        p = hf_hub_download(repo, shard, repo_type='dataset')
        out.extend(decode_parquet(p, n - len(out), size, schema))
    return out[:n]


def index_split_train_test(bgrs, test_frac, rng):
    """对非 face-swap 源:同一 repo 取 train_n+test_n 张,按索引切分避免重叠。"""
    idx = list(range(len(bgrs)))
    rng.shuffle(idx)
    n_test = int(len(bgrs) * test_frac / (1 + test_frac))  # 近似
    return idx, n_test


def save_jpg(bgr, path, quality_jitter):
    q = int(np.random.randint(75, 96)) if quality_jitter else 95
    return cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='./data_kyc')
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--quality-jitter', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    out = Path(args.out)
    (out / 'train' / 'real').mkdir(parents=True, exist_ok=True)
    (out / 'train' / 'fake').mkdir(parents=True, exist_ok=True)
    (out / 'test' / 'real').mkdir(parents=True, exist_ok=True)

    summary = []
    for name, repo, schema, train_n, test_n, role, _ in SOURCES:
        print(f"\n[{name}] {repo} (schema={schema}, role={role})")
        # face-swap: train/test 来自不同 parquet(零泄漏)
        if name == 'faceswap':
            tr = decode_source(name, repo, schema, train_n, args.size, 'train')
            te = decode_source(name, repo, schema, test_n, args.size, 'test')
        else:
            # 取 train_n + test_n 张,前 test_n 作 test,其余作 train(无重叠)
            total = decode_source(name, repo, schema, train_n + test_n, args.size, 'train')
            rng.shuffle(total)
            te = total[:test_n]
            tr = total[test_n:test_n + train_n]

        # real 统一存 train/real 与 test/real;fake 按源存 test/<name>/fake
        ntr = nte = 0
        for i, bgr in enumerate(tr):
            if role == 'real':
                p = out / 'train' / 'real' / f"{name}_{i:05d}.jpg"
            else:
                p = out / 'train' / 'fake' / f"{name}_{i:05d}.jpg"
            if save_jpg(bgr, p, args.quality_jitter):
                ntr += 1
        for i, bgr in enumerate(te):
            if role == 'real':
                p = out / 'test' / 'real' / f"{name}_{i:05d}.jpg"
            else:
                p = out / 'test' / name / 'fake' / f"{name}_{i:05d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
            if save_jpg(bgr, p, args.quality_jitter):
                nte += 1
        print(f"  {name}: train={ntr} test={nte}")
        summary.append((name, role, ntr, nte))

    print("\n=== 汇总 ===")
    print(f"{'源':<12}{'角色':<10}{'train':>7}{'test':>7}")
    tr_real = tr_fake = te_real = te_fake = 0
    for name, role, ntr, nte in summary:
        print(f"{name:<12}{role:<10}{ntr:>7}{nte:>7}")
        if role == 'real':
            tr_real += ntr; te_real += nte
        else:
            tr_fake += ntr; te_fake += nte
    print("-" * 36)
    print(f"{'train real':<22}{tr_real}\n{'train fake':<22}{tr_fake}")
    print(f"{'test real':<22}{te_real}\n{'test fake':<22}{te_fake}")
    print(f"\n训练集: {out}/train/{{real,fake}}/  测试集: {out}/test/{{real,<源>/fake}}/")


if __name__ == '__main__':
    main()
