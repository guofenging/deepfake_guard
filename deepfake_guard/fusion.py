"""推理融合:forensic_score + deep_prob -> 决策/置信度。

Case A(仅取证):final = forensic_score。
Case B(双可用):不确定感知加权 + 分歧惩罚。
"""


def fuse(forensic_score, deep_prob=None, alpha=0.6, uncertainty_margin=0.15,
         threshold=0.5):
    """
    :param forensic_score: 取证分 [0,1],恒可用
    :param deep_prob: 深度模型 P(fake) [0,1] 或 None
    :param alpha: 深度模型权重(默认 0.6,存在权重时更信深模型)
    :param uncertainty_margin: 深模型游移区间
    :param threshold: 判定阈值
    :return: dict(score, is_fake, confidence, deep_uncertain, disagreement, alpha_used)
    """
    fs = float(forensic_score)
    if deep_prob is None:
        final = fs
        disagreement = 0.0
        deep_uncertain = False
        alpha_used = 0.0
    else:
        dp = float(deep_prob)
        deep_uncertain = abs(dp - 0.5) < uncertainty_margin
        alpha_used = 0.5 * alpha if deep_uncertain else alpha  # 游移时降权,更信取证
        final = alpha_used * dp + (1.0 - alpha_used) * fs
        disagreement = abs(dp - fs)

    is_fake = final >= threshold
    confidence = (1.0 - disagreement) * abs(final - 0.5) * 2.0
    confidence = float(max(0.0, min(1.0, confidence)))
    return {
        'score': float(final),
        'is_fake': bool(is_fake),
        'confidence': confidence,
        'deep_uncertain': bool(deep_uncertain),
        'disagreement': float(disagreement),
        'alpha_used': float(alpha_used),
    }


def fuse_production(forensic_score, deep_prob=None, faces_found=0,
                    contributions=None, expect_face=True, preset='BALANCED',
                    alpha=0.6, **kwargs):
    """薄封装:融合 + 生产决策。返回 {融合内部, decision}。"""
    from .decision import decide
    f = fuse(forensic_score, deep_prob, alpha=alpha)
    dec = decide(forensic_score, deep_prob, faces_found=faces_found,
                 disagreement=f['disagreement'], contributions=contributions,
                 expect_face=expect_face, preset=preset, alpha=alpha,
                 score=f['score'], confidence=f['confidence'])
    return {'fusion': f, 'decision': dec}
