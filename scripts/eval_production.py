"""生产级决策评估:在留出测试集上报 FAR/FRR/各源率 + preset 权衡。

核心指标(签名用):
  FAR = mean(decision=='PASS' | true==1)  假→放行(安全风险,须极低)
  FRR = mean(decision=='BLOCK'| true==0)  真→拦截(客户伤害,须极低)
  real friction = mean(real→REVIEW+BLOCK) 人工负担

用法:
  python eval_production.py --weights checkpoints_kyc/deepfake_best.pth \
      --test-root data_kyc/test --preset BALANCED --csv production_report.csv
  python eval_production.py --weights ... --all-presets   # 三档权衡表
"""
import os
import csv
import glob
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from deepfake_guard import DeepfakeDetector as _Det


def load_bgr(path, size=512):
    import cv2
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if max(h, w) > size:
        s = size / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
    return bgr


def collect(test_root):
    """返回 [(path, true_label, source)]。real=0, fake=1。"""
    items = []
    for p in glob.glob(os.path.join(test_root, 'real', '*.jpg')):
        items.append((p, 0, 'real'))
    for gen in os.listdir(test_root):
        gdir = os.path.join(test_root, gen, 'fake')
        if os.path.isdir(gdir):
            for p in glob.glob(os.path.join(gdir, '*.jpg')):
                items.append((p, 1, gen))
    return items


def run_once(detector, items):
    """对每个图跑一次轻量推理(whole-only 深度 + 取证),返回中间记录。
    score/forensic 与 preset 无关,只算一次,供多 preset 复用。"""
    import torch
import os as _os, sys as _s; _s.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from deepfake_guard.utils import load_image
    from deepfake_guard.fusion import fuse
    recs = []
    for i, (path, label, source) in enumerate(items):
        bgr, gray = load_image(path, detector.max_size)
        faces = detector.face_finder.detect(bgr)
        fr = detector.forensic.analyze(bgr, gray, faces=faces)
        deep_prob = None
        if detector.model is not None:
            # two_crop 推理(whole + face crop),与生产一致
            deep_prob, _ = detector._deep_forward(bgr, gray, faces)
        f = fuse(fr['score'], deep_prob, alpha=detector.alpha)
        recs.append({
            'true_label': label, 'source': source, 'score': f['score'],
            'confidence': f['confidence'], 'disagreement': f['disagreement'],
            'forensic_score': fr['score'], 'deep_prob': deep_prob,
            'contributions': fr['contributions'], 'faces_found': len(faces),
        })
        if (i + 1) % 300 == 0:
            print(f"  已推理 {i+1}/{len(items)}", flush=True)
    return recs


def decide_recs(recs, detector, preset):
    """对中间记录按 preset 重新决策(复用已算 score/forensic,极快)。"""
    from deepfake_guard.decision import decide
    out = []
    for r in recs:
        dec = decide(r['forensic_score'], r['deep_prob'],
                     faces_found=r['faces_found'], disagreement=r['disagreement'],
                     contributions=r['contributions'], expect_face=detector.expect_face,
                     preset=preset, alpha=detector.alpha,
                     score=r['score'], confidence=r['confidence'])
        out.append({'true_label': r['true_label'], 'source': r['source'],
                    'decision': dec['decision'], 'score': r['score']})
    return out


def report(recs, preset):
    """计算并打印指标。"""
    real = [r for r in recs if r['true_label'] == 0]
    fake = [r for r in recs if r['true_label'] == 1]
    labels = np.array([r['true_label'] for r in recs])
    scores = np.array([r['score'] for r in recs])

    def rate(rs, dec):
        return 100.0 * sum(1 for r in rs if r['decision'] == dec) / max(len(rs), 1)

    far = sum(1 for r in fake if r['decision'] == 'PASS') / max(len(fake), 1)
    frr = sum(1 for r in real if r['decision'] == 'BLOCK') / max(len(real), 1)
    real_friction = sum(1 for r in real if r['decision'] in ('REVIEW', 'BLOCK')) / max(len(real), 1)

    auc = roc_auc_score(labels, scores) if len(set(labels.tolist())) > 1 else float('nan')
    fpr, tpr, _ = roc_curve(labels, scores)
    eer = fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))] if len(fpr) > 1 else float('nan')

    print(f"\n=== 生产评估: preset={preset} ===")
    print(f"{'类别':<14}{'n':>6}{'PASS%':>9}{'BLOCK%':>9}{'REVIEW%':>9}{'均分':>9}")
    print_row('real(全部)', real)
    print_row('fake(全部)', fake)
    sources = sorted(set(r['source'] for r in fake))
    for s in sources:
        print_row(f'  {s}', [r for r in fake if r['source'] == s])
    print("-" * 56)
    print(f"FAR  (假→放行)   = {far:.4f}   <-- 安全风险")
    print(f"FRR  (真→拦截)   = {frr:.4f}   <-- 客户伤害")
    print(f"real friction(真→REVIEW+BLOCK) = {real_friction:.4f}  <-- 人工负担")
    print(f"AUC = {auc:.4f}   EER = {eer:.4f}")
    return {'preset': preset, 'FAR': far, 'FRR': frr, 'real_friction': real_friction,
            'AUC': auc, 'EER': eer, 'n_real': len(real), 'n_fake': len(fake)}


def print_row(name, rs):
    if not rs:
        return
    n = len(rs)
    p = 100 * sum(1 for r in rs if r['decision'] == 'PASS') / n
    b = 100 * sum(1 for r in rs if r['decision'] == 'BLOCK') / n
    rev = 100 * sum(1 for r in rs if r['decision'] == 'REVIEW') / n
    mean = np.mean([r['score'] for r in rs])
    print(f"{name:<14}{n:>6}{p:>9.1f}{b:>9.1f}{rev:>9.1f}{mean:>9.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--test-root', default='data_kyc/test')
    ap.add_argument('--preset', default='BALANCED', choices=['STRICT', 'BALANCED', 'LENIENT'])
    ap.add_argument('--all-presets', action='store_true', help='三档 preset 权衡表')
    ap.add_argument('--csv', help='写明细 CSV')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    items = collect(args.test_root)
    print(f"测试集: {len(items)} 张 (real={sum(1 for i in items if i[1]==0)}, "
          f"fake={sum(1 for i in items if i[1]==1)})")
    if not items:
        print(f"未在 {args.test_root} 找到测试图", ); return

    presets = ['STRICT', 'BALANCED', 'LENIENT'] if args.all_presets else [args.preset]
    summary = []
    import builtins
    _print = builtins.print
    # 只算一次推理(forensic+deep),多 preset 复用
    builtins.print = lambda *a, **k: None  # 静默 detector 构造的 print
    det = _Det(weights_path=args.weights, device=args.device,
                                         two_crop=False, preset='BALANCED', expect_face=True)
    builtins.print = _print
    print(f"推理 {len(items)} 张(只算一次,供 {len(presets)} 个 preset 复用)...")
    mid = run_once(det, items)
    for preset in presets:
        recs = decide_recs(mid, det, preset)
        s = report(recs, preset)
        summary.append(s)
        if args.csv and preset == args.preset:
            with open(args.csv, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['source', 'decision', 'score'])
                for r in recs:
                    w.writerow([r['source'], r['decision'], round(r['score'], 4)])
        if args.csv and preset == args.preset:
            with open(args.csv, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['path_true_label_source', 'decision', 'score'])
                for r in recs:
                    w.writerow([r['source'], r['decision'], round(r['score'], 4)])

    if args.all_presets:
        print("\n=== preset 权衡表 ===")
        print(f"{'preset':<10}{'FAR':>9}{'FRR':>9}{'real摩擦':>11}{'AUC':>9}{'EER':>9}")
        for s in summary:
            print(f"{s['preset']:<10}{s['FAR']:>9.4f}{s['FRR']:>9.4f}"
                  f"{s['real_friction']:>11.4f}{s['AUC']:>9.4f}{s['EER']:>9.4f}")


if __name__ == '__main__':
    main()
