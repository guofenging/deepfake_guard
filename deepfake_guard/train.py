"""训练管线:数据集/增强/loss/指标(AUC,ACC,EER)/checkpoint/CLI。

用法:
  python -m deepfake_guard.train --data ./data --epochs 25 --batch-size 32
数据布局:
  data/real/*  data/fake/*   (嵌套子目录可)
  或 data/{train,val}/{real,fake}/
"""
import os
import sys
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .utils import iter_images, extract_noise_residual, fft_mag, select_device
from .model import build_model, DeepfakeNet
from .forensic import ForensicDetector
from .face import FaceFinder
from .augment import build_transforms, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

# 向后兼容:旧代码 import train.build_transforms
__all__ = ['build_transforms', 'compute_freq_map', 'make_heatmap_gt']


def compute_freq_map(rgb_uint8):
    """由 RGB uint8 (H,W,3) 计算 1ch 224 频域图:log(1+|FFT(残差)|) 归一化。"""
    import cv2
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    r = extract_noise_residual(gray, method='gaussian')
    mag, _ = fft_mag(r, crop_square=True)
    mag = cv2.resize(mag, (IMG_SIZE, IMG_SIZE))
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag.astype(np.float32)


def make_heatmap_gt(bgr, faces, label, source, img_size=IMG_SIZE):
    """生成热图伪 GT(H,W float [0,1])。
    faceswap fake -> 模糊 ring_mask(接缝);aigen fake -> 模糊 face_mask;
    real/landscape -> 零。"""
    import cv2
    gt = np.zeros((img_size, img_size), dtype=np.float32)
    if label != 1 or not faces:
        return gt
    h, w = bgr.shape[:2]
    f = faces[0]
    box = (f['x'], f['y'], f['w'], f['h'])
    if source == 'faceswap':
        mask = FaceFinder.ring_mask((h, w), box, f['box_expanded'], ring_frac=0.3)
    else:  # aigen:整脸合成
        ex, ey, ew, eh = f['box_expanded']
        mask = np.zeros((h, w), dtype=bool)
        mask[ey:ey + eh, ex:ex + ew] = True
    if mask.any():
        mask = mask.astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), max(w, h) * 0.03)
        gt = cv2.resize(mask, (img_size, img_size))
        gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-8)
    return gt.astype(np.float32)


class DeepfakeDataset(Dataset):
    """样本可为 2-tuple (path,label) 或 4-tuple (path,label,crop_mode,source)。
    crop_mode: 'whole'|'face'(face 时裁到 box_expanded)。"""

    def __init__(self, samples, transform=None, with_aux=True, with_heatmap=True,
                 precompute_aux=False):
        self.samples = samples
        self.transform = transform
        self.with_aux = with_aux
        self.with_heatmap = with_heatmap
        self.forensic = ForensicDetector()
        self._face_finder = None  # 懒加载(支持 num_workers>0 多进程)

    @property
    def face_finder(self):
        if self._face_finder is None:
            self._face_finder = FaceFinder()
        return self._face_finder
        # aux 预计算缓存:按 path 算一次,避免每 epoch 重算 8 取证特征(最大开销)
        self._aux_cache = {}
        if with_aux and precompute_aux:
            self._precompute_aux()

    def __len__(self):
        return len(self.samples)

    def _precompute_aux(self):
        """预计算每个唯一 path 的 aux_target(取证 logit),缓存供 __getitem__ 复用。
        两 crop 的 face 模式复用 whole 的 aux_target,避免重复计算。"""
        import cv2
        seen = set()
        paths = []
        for s in self.samples:
            p = s[0]
            if p not in seen:
                seen.add(p)
                paths.append(p)
        print(f"  [aux预计算] {len(paths)} 张唯一图 ...", flush=True)
        for i, p in enumerate(paths):
            bgr = cv2.imread(p)
            if bgr is None:
                self._aux_cache[p] = 0.0
                continue
            h, w = bgr.shape[:2]
            if max(h, w) > 512:
                sc = 512 / max(h, w)
                bgr = cv2.resize(bgr, (int(w * sc), int(h * sc)))
            faces = self.face_finder.detect(bgr)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            fr = self.forensic.analyze(bgr, gray, faces=faces)
            self._aux_cache[p] = float(np.clip(fr['logit'], -4, 4))
            if (i + 1) % 1000 == 0:
                print(f"    {i+1}/{len(paths)}", flush=True)
        print(f"  [aux预计算] 完成", flush=True)

    def _parse(self, s):
        if len(s) == 4:
            return s[0], s[1], s[2], s[3]
        return s[0], s[1], 'whole', 'real'

    def __getitem__(self, idx):
        import cv2
        from PIL import Image
        path, label, crop_mode, source = self._parse(self.samples[idx])
        bgr = cv2.imread(path)
        if bgr is None:
            # 兜底:返回一个空白样本(极少触发)
            return self.__getitem__((idx + 1) % len(self))
        h, w = bgr.shape[:2]
        if max(h, w) > 512:
            sc = 512 / max(h, w)
            bgr = cv2.resize(bgr, (int(w * sc), int(h * sc)))

        faces = self.face_finder.detect(bgr)
        # 两 crop:face 模式裁到 box_expanded
        if crop_mode == 'face' and faces:
            ex, ey, ew, eh = faces[0]['box_expanded']
            crop = bgr[ey:ey + eh, ex:ex + ew]
            if crop.size > 0:
                bgr = crop
                faces = []  # crop 内不再有脸框

        rgb_pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.transform:
            img = self.transform(rgb_pil)
        else:
            img = rgb_pil

        # freq_map 由增强后张量反算(谱分支同步增强)
        rgb_u8 = (img.permute(1, 2, 0).numpy() * np.array(IMAGENET_STD) +
                  np.array(IMAGENET_MEAN))
        rgb_u8 = np.clip(rgb_u8 * 255, 0, 255).astype(np.uint8)
        freq = compute_freq_map(rgb_u8)

        item = {'rgb': img, 'freq': torch.from_numpy(freq).unsqueeze(0),
                'label': float(label), 'source': source}
        if self.with_aux:
            if self._aux_cache:
                item['aux_target'] = self._aux_cache.get(path, 0.0)
            else:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                fr = self.forensic.analyze(bgr, gray, faces=faces)
                item['aux_target'] = float(np.clip(fr['logit'], -4, 4))
        if self.with_heatmap:
            item['heat_gt'] = torch.from_numpy(
                make_heatmap_gt(bgr, faces, label, source).astype(np.float32)).unsqueeze(0)
        return item


# ----------------------------- 数据收集 -----------------------------
def gather_samples(data_root, split=None):
    """返回 (real_list, fake_list) of paths。split in {train,val} or None。"""
    root = Path(data_root)
    if split:
        root = root / split
    real, fake = [], []
    real_dir = root / 'real'
    fake_dir = root / 'fake'
    if real_dir.exists():
        real = list(iter_images(str(real_dir)))
    if fake_dir.exists():
        fake = list(iter_images(str(fake_dir)))
    return real, fake


def make_splits(data_root, val_split=0.2, seed=0, max_per_class=None):
    rt, ft = gather_samples(data_root, 'train')
    rv, fv = gather_samples(data_root, 'val')
    has_explicit = bool(rt or ft or rv or fv)
    if has_explicit:
        if max_per_class:
            rng = np.random.RandomState(seed)
            def _cap(paths):
                if len(paths) > max_per_class:
                    idx = list(range(len(paths))); rng.shuffle(idx)
                    paths = [paths[i] for i in idx[:max_per_class]]
                return paths
            rt, ft, rv, fv = _cap(rt), _cap(ft), _cap(rv), _cap(fv)
        train = [(p, 0) for p in rt] + [(p, 1) for p in ft]
        val = [(p, 0) for p in rv] + [(p, 1) for p in fv]
        return train, val
    # 无显式划分:合并后分层 80/20
    real, fake = gather_samples(data_root)
    rng = np.random.RandomState(seed)

    def _split(paths):
        paths = list(paths)
        rng.shuffle(paths)
        k = int(len(paths) * (1 - val_split))
        return paths[:k], paths[k:]
    r_tr, r_va = _split(real)
    f_tr, f_va = _split(fake)
    train = [(p, 0, 'whole', 'real') for p in r_tr]
    val = [(p, 0, 'whole', 'real') for p in r_va]
    # fake:含脸源(aigen/faceswap)生成 whole+face 两条;landscape 只 whole
    for p in f_tr:
        train.append((p, 1, 'whole', 'fake'))
    for p in f_va:
        val.append((p, 1, 'whole', 'fake'))
    return train, val


def expand_two_crop(samples, face_finder=None, face_sources=None):
    """对含脸 fake 源复制成 whole+face 两条(两 crop 训练)。
    face_sources: 视为含脸的源标签集合;默认 {'fake'}(所有 fake)。
    返回新样本列表。face_finder 可选,用于预筛真实含脸的图。"""
    if face_sources is None:
        face_sources = {'fake'}
    out = []
    for s in samples:
        path, label, _, source = (s if len(s) == 4 else (s[0], s[1], 'whole', 'real'))
        out.append((path, label, 'whole', source))
        if label == 1 and source in face_sources:
            out.append((path, label, 'face', source))
    return out


# ----------------------------- 指标 -----------------------------
def compute_metrics(probs, labels):
    from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    metrics = {}
    if len(set(labels.tolist())) > 1:
        metrics['auc'] = float(roc_auc_score(labels, probs))
        fpr, tpr, thr = roc_curve(labels, probs)
        # EER: FPR == 1 - TPR
        eer_idx = np.nanargmin(np.abs(fpr - (1 - tpr)))
        metrics['eer'] = float(fpr[eer_idx])
        metrics['eer_thr'] = float(thr[eer_idx])
    else:
        metrics['auc'] = float('nan')
        metrics['eer'] = float('nan')
        metrics['eer_thr'] = 0.5
    metrics['acc'] = float(accuracy_score(labels, (probs >= 0.5).astype(int)))
    return metrics


# ----------------------------- 训练循环 -----------------------------
def train_one_epoch(model, loader, optimizer, criterion, bce_pos_weight, device,
                    use_aux, use_heatmap, aux_weight=0.1, heat_weight=0.05,
                    freeze_backbone=False):
    model.train()
    for p in model.rgb_features.parameters():
        p.requires_grad = not freeze_backbone
    total_loss = 0.0
    n = 0
    for batch in loader:
        rgb = batch['rgb'].to(device)
        freq = batch['freq'].to(device)
        y = batch['label'].to(device).float().unsqueeze(1)
        out = model(rgb, freq, return_aux=use_aux, return_heatmap=use_heatmap)
        logit = out['logit']
        if bce_pos_weight is not None:
            loss = nn.functional.binary_cross_entropy_with_logits(
                logit, y, pos_weight=bce_pos_weight)
        else:
            loss = criterion(logit, y)
        if use_aux and 'aux_freq_pred' in out:
            aux_t = batch['aux_target'].to(device).float().unsqueeze(1)
            loss = loss + aux_weight * nn.functional.mse_loss(out['aux_freq_pred'], aux_t)
        if use_heatmap and 'heatmap' in out and 'heat_gt' in batch:
            gt = batch['heat_gt'].to(device)
            loss = loss + heat_weight * F.binary_cross_entropy(
                out['heatmap'].clamp(1e-6, 1 - 1e-6), gt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * rgb.size(0)
        n += rgb.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        rgb = batch['rgb'].to(device)
        freq = batch['freq'].to(device)
        out = model(rgb, freq, return_aux=False, return_heatmap=False)
        p = torch.sigmoid(out['logit']).cpu().numpy().ravel()
        probs.extend(p.tolist())
        labels.extend(batch['label'].numpy().tolist())
    return compute_metrics(probs, labels), probs, labels


def main():
    ap = argparse.ArgumentParser(description='训练 deepfake 检测器')
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--img-size', type=int, default=IMG_SIZE)
    ap.add_argument('--out', default='./checkpoints')
    ap.add_argument('--val-split', type=float, default=0.2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--resume', default=None)
    ap.add_argument('--no-aux', action='store_true')
    ap.add_argument('--no-heatmap', action='store_true')
    ap.add_argument('--no-two-crop', action='store_true',
                    help='关闭两 crop(含脸 fake 不复制 whole+face,加速)')
    ap.add_argument('--aug-strength', default='standard', choices=['light', 'standard', 'heavy'])
    ap.add_argument('--heatmap-weight', type=float, default=0.05)
    ap.add_argument('--aux-weight', type=float, default=0.1)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--max-per-class', type=int, default=None, help='限制每类样本数(加速)')
    args = ap.parse_args()

    use_aux = not args.no_aux
    use_heatmap = not args.no_heatmap
    two_crop = not args.no_two_crop
    device = select_device(args.device)
    print(f"[train] 设备: {device}  aux={use_aux} heatmap={use_heatmap} "
          f"two_crop={two_crop} aug={args.aug_strength}")

    train_samples, val_samples = make_splits(args.data, args.val_split,
                                             max_per_class=args.max_per_class)
    if not train_samples:
        print(f"[train] 未在 {args.data} 下找到 data/real 或 data/fake 图片", file=sys.stderr)
        sys.exit(1)
    # 两 crop:含脸 fake 复制 whole+face
    if two_crop:
        train_samples = expand_two_crop(train_samples)
        val_samples = expand_two_crop(val_samples)
    print(f"[train] 训练 {len(train_samples)}  验证 {len(val_samples)}")

    train_ds = DeepfakeDataset(train_samples,
                               build_transforms(True, args.img_size, args.aug_strength, kyc=True),
                               use_aux, use_heatmap, precompute_aux=use_aux)
    val_ds = DeepfakeDataset(val_samples,
                             build_transforms(False, args.img_size, args.aug_strength, kyc=False),
                             with_aux=False, with_heatmap=False)  # 验证集不算 aux/热图,加速

    # 类别不平衡:WeightedRandomSampler
    labels = [s[1] for s in train_samples]
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights_per = 1.0 / (counts + 1e-6)
    sample_w = np.array([weights_per[l] for l in labels])
    sampler = WeightedRandomSampler(sample_w.tolist(), num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers) if val_samples else None

    model = build_model(num_classes=1, pretrained=True, aux_head=use_aux,
                        heatmap=use_heatmap, device=str(device))
    if args.resume and os.path.exists(args.resume):
        model.load_weights(args.resume, map_location=str(device))
        print(f"[train] 恢复权重: {args.resume}")

    pos_weight = torch.tensor([counts[0] / (counts[1] + 1e-6)], dtype=torch.float32, device=device) \
        if counts[1] > 0 else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, 'log.csv')
    with open(log_path, 'w') as f:
        f.write('epoch,train_loss,val_auc,val_acc,val_eer\n')

    best_auc = -1.0
    warmup = 2
    for epoch in range(1, args.epochs + 1):
        freeze = epoch <= warmup
        tloss = train_one_epoch(model, train_loader, optimizer, criterion,
                                pos_weight, device, use_aux, use_heatmap,
                                args.aux_weight, args.heatmap_weight, freeze)
        scheduler.step()
        line = f"{epoch},{tloss:.4f}"
        if val_loader is not None:
            m, _, _ = evaluate(model, val_loader, device)
            print(f"[epoch {epoch}/{args.epochs}] loss={tloss:.4f} "
                  f"auc={m['auc']:.4f} acc={m['acc']:.4f} eer={m['eer']:.4f}")
            line += f",{m['auc']:.4f},{m['acc']:.4f},{m['eer']:.4f}"
            if not np.isnan(m['auc']) and m['auc'] > best_auc:
                best_auc = m['auc']
                model.save_weights(os.path.join(args.out, 'deepfake_best.pth'))
                print(f"  -> 新最优 AUC={best_auc:.4f},已保存 deepfake_best.pth")
        else:
            print(f"[epoch {epoch}/{args.epochs}] loss={tloss:.4f} (无验证集)")
        model.save_weights(os.path.join(args.out, 'last.pth'))
        with open(log_path, 'a') as f:
            f.write(line + '\n')

    print(f"[train] 完成。最优 val AUC={best_auc:.4f}")


if __name__ == '__main__':
    main()
