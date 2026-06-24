"""deepfake_guard CLI:单图/批量检测 + 可视化。

用法:
  python scripts/detect.py image.jpg --weights weights/deepfake_guard_best.pth --preset STRICT
  python scripts/detect.py --folder ./imgs --weights ... --csv report.csv --no-show
  python scripts/detect.py image.jpg --weights ... --save-viz ./viz --no-show
"""
import os
import sys
import argparse
import numpy as np
import cv2

# 项目根加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepfake_guard import DeepfakeDetector
from deepfake_guard.utils import load_image, extract_noise_residual, fft_mag


def visualize(detector, image_path, save_dir=None, show=True):
    """生成 2x3 分析图。"""
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage import exposure
    from scipy.ndimage import maximum_filter

    result = detector.comprehensive_detection(image_path)
    bgr, gray = load_image(image_path, max_size=detector.max_size)
    residual = extract_noise_residual(gray, method='gaussian')
    mag, _ = fft_mag(gray)
    mag_eq = exposure.equalize_hist(mag)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    vis = bgr.copy()
    for f in result['faces']:
        cv2.rectangle(vis, (f['x'], f['y']), (f['x'] + f['w'], f['y'] + f['h']), (0, 255, 0), 2)
    axes[0, 0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f'Original\n{result["decision"]} ({result["confidence"]*100:.0f}%)')
    axes[0, 0].axis('off')
    axes[0, 1].imshow(residual, cmap='gray'); axes[0, 1].set_title('Noise Residual'); axes[0, 1].axis('off')
    cy, cx = mag_eq.shape[0] // 2, mag_eq.shape[1] // 2
    radius = min(mag_eq.shape) // 6
    center = mag_eq[cy - radius:cy + radius, cx - radius:cx + radius]
    local_max = maximum_filter(center, size=3)
    peaks = int(np.sum((center == local_max) & (center > np.percentile(center, 90))))
    axes[0, 2].imshow(mag_eq, cmap='hot'); axes[0, 2].set_title(f'Freq Spectrum (peaks={peaks})'); axes[0, 2].axis('off')
    h, w = residual.shape; rs = 50
    vh, vw = h // rs, w // rs
    vmap = np.zeros((vh, vw))
    for i in range(vh):
        for j in range(vw):
            vmap[i, j] = np.var(residual[i * rs:(i + 1) * rs, j * rs:(j + 1) * rs])
    axes[1, 0].imshow(vmap, cmap='viridis'); axes[1, 0].set_title('Noise Variance Map'); axes[1, 0].axis('off')
    if result['details']['deep_used'] and detector.model is not None:
        _, heat = detector._deep_forward(bgr, gray, result['faces'])
        heat_resized = cv2.resize(heat, (bgr.shape[1], bgr.shape[0]))
        axes[1, 1].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        axes[1, 1].imshow(heat_resized, cmap='jet', alpha=0.45)
        axes[1, 1].set_title('Forgery Heatmap (deep)')
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hl = hsv[:, :, 2] > np.percentile(hsv[:, :, 2], 95)
        axes[1, 1].imshow(hl, cmap='gray'); axes[1, 1].set_title('Highlights')
    axes[1, 1].axis('off')
    for i, col in enumerate(('b', 'g', 'r')):
        hist = cv2.calcHist([bgr], [i], None, [256], [0, 256])
        axes[1, 2].plot(hist, color=col, alpha=0.7)
    axes[1, 2].set_title('Color Histogram'); axes[1, 2].set_xlim([0, 256])
    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        outp = os.path.join(save_dir, os.path.basename(image_path) + '_viz.png')
        plt.savefig(outp); print(f"可视化已保存: {outp}")
    if show:
        plt.show()
    plt.close(fig)
    return result


def print_result(r):
    print(f"\n{'='*55}")
    print(f"图片: {r.get('image_id')}")
    print(f"决策: {r['decision']}   (综合分: {r['score']:.3f}, 置信度: {r['confidence']*100:.1f}%)")
    print(f"耗时: {r['latency_ms']:.0f} ms   人脸数: {len(r['faces'])}")
    d = r['details']
    print(f"取证分: {d['forensic_score']:.3f}  深度分: {d['deep_prob']}")
    if r.get('risk_factors'):
        print("风险因素:")
        for rf in r['risk_factors']:
            print(f"  - {rf}")
    print('='*55)


def main():
    ap = argparse.ArgumentParser(description='deepfake_guard 检测 CLI(KYC 生产级)')
    ap.add_argument('image', nargs='?', help='单图路径')
    ap.add_argument('--folder', help='批量:递归处理文件夹')
    ap.add_argument('--weights', default='weights/deepfake_guard_best.pth', help='权重路径')
    ap.add_argument('--forensic-only', action='store_true', help='强制仅取证')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--alpha', type=float, default=0.85, help='深度模型融合权重')
    ap.add_argument('--whole-only', action='store_true', help='深度模型只看全图(最快)')
    ap.add_argument('--preset', default='STRICT', choices=['STRICT', 'BALANCED', 'LENIENT'])
    ap.add_argument('--no-expect-face', action='store_true', help='不强制要求人脸')
    ap.add_argument('--profile', action='store_true', help='打印各阶段耗时')
    ap.add_argument('--save-viz', metavar='DIR', help='保存可视化到目录')
    ap.add_argument('--no-show', action='store_true', help='不弹窗')
    ap.add_argument('--csv', help='批量结果写 CSV')
    args = ap.parse_args()

    detector = DeepfakeDetector(
        weights_path=args.weights, device=args.device,
        forensic_only=args.forensic_only, alpha=args.alpha,
        two_crop=not args.whole_only,
        expect_face=not args.no_expect_face, preset=args.preset,
        profile=args.profile)

    if args.folder:
        results = detector.detect_folder(args.folder)
        for r in results:
            print_result(r)
        if args.csv:
            import csv as _csv
            with open(args.csv, 'w', newline='') as f:
                w = _csv.writer(f)
                w.writerow(['image', 'decision', 'score', 'confidence', 'latency_ms',
                            'forensic', 'deep', 'faces', 'risk_factors'])
                for r in results:
                    w.writerow([r.get('image_id'), r['decision'], r['score'],
                                r['confidence'], r['latency_ms'],
                                r['details']['forensic_score'], r['details']['deep_prob'],
                                len(r['faces']), '; '.join(r.get('risk_factors', []))])
            print(f"批量结果已写入: {args.csv}")
        return

    if not args.image:
        ap.error('单图模式需提供 image 路径,或用 --folder 批量')
    try:
        if args.save_viz or not args.no_show:
            r = visualize(detector, args.image, save_dir=args.save_viz, show=not args.no_show)
        else:
            r = detector.comprehensive_detection(args.image)
        print_result(r)
    except Exception as e:
        print(f"执行出错: {e}")
        import traceback; traceback.print_exc()


if __name__ == '__main__':
    main()
