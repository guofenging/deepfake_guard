"""从 HuggingFace 抽样 GenImage 风格 real/fake 数据集,落盘到 data/{real,fake}/。

数据源(均公开、非 gated、无需 token):
  fake = bitmind/GenImage_MidJourney  (Midjourney 生成图,单 image 列)
  real = bitmind/bm-real              (真实摄影,单 image 列,与 fake 同构)

落盘为 jpg(resize 短边到 --size,quality 95),直接对接 deepfake_guard.train。

用法:
  python prepare_genimage.py --n 1000 --out ./data
  python prepare_genimage.py --n 200 --out ./data --size 512   # 快速冒烟
"""
import io
import os
import argparse
import numpy as np
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
import cv2

FAKE_REPO = 'bitmind/GenImage_MidJourney'
REAL_REPO = 'bitmind/bm-real'


def list_shards(repo):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type='dataset')
    return sorted([f for f in files if f.endswith('.parquet')])


def sample_images(repo, n, size, out_dir, label_prefix):
    """从 repo 顺序下载分片,解码图片,取前 n 张落盘。返回写入数。"""
    shards = list_shards(repo)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    idx = 0
    for shard in shards:
        if written >= n:
            break
        print(f"  [{label_prefix}] 下载分片 {shard} ...")
        p = hf_hub_download(repo, shard, repo_type='dataset')
        pf = pq.ParquetFile(p)
        # 逐 row group 读取,避免一次性载入整分片内存
        for rg in range(pf.num_row_groups):
            if written >= n:
                break
            table = pf.read_row_group(rg, columns=['image'])
            col = table.column('image').to_pylist()
            for item in col:
                if written >= n:
                    break
                raw = item.get('bytes') if isinstance(item, dict) else None
                if raw is None:
                    continue
                try:
                    img = Image.open(io.BytesIO(raw)).convert('RGB')
                except Exception:
                    continue
                # resize 短边到 size
                w, h = img.size
                if min(w, h) > size:
                    s = size / min(w, h)
                    img = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
                arr = np.array(img)[:, :, ::-1]  # RGB->BGR
                outp = out_dir / f"{label_prefix}_{idx:05d}.jpg"
                ok = cv2.imwrite(str(outp), arr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ok:
                    written += 1
                idx += 1
        # 删除缓存分片以省磁盘(hf_hub_download 缓存保留,这里不动)
        print(f"  [{label_prefix}] 累计 {written}/{n}")
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1000, help='每类抽样数量')
    ap.add_argument('--out', default='./data')
    ap.add_argument('--size', type=int, default=512, help='短边 resize')
    ap.add_argument('--real-repo', default=REAL_REPO)
    ap.add_argument('--fake-repo', default=FAKE_REPO)
    args = ap.parse_args()

    print(f"抽样 fake <- {args.fake_repo}")
    nf = sample_images(args.fake_repo, args.n, args.size,
                       os.path.join(args.out, 'fake'), 'fake')
    print(f"抽样 real <- {args.real_repo}")
    nr = sample_images(args.real_repo, args.n, args.size,
                       os.path.join(args.out, 'real'), 'real')

    print(f"\n完成: fake={nf} real={nr}  -> {args.out}/{{real,fake}}/")
    if nf == 0 or nr == 0:
        print("警告: 某一类为 0,请检查数据源或网络", flush=True)


if __name__ == '__main__':
    main()
