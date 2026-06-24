"""生产决策层:置信度分层(PASS/BLOCK/REVIEW)+ 可审计 risk_factors。

消费 fusion.fuse() 输出 + forensic.contributions,输出 KYC 可用决策。
这是生产化的核心交付:解决"误杀真人成本高"→ 三态分层 + 人工转接。
"""
from .fusion import fuse

# 严格度预设。block: score>= -> BLOCK; pass: score<= -> PASS; 中间 -> REVIEW
STRICTNESS_PRESETS = {
    'STRICT':   {'block': 0.50, 'pass': 0.25, 'no_face_action': 'BLOCK',
                 'disagree_force_review': 0.30, 'min_conf_to_override': 0.5},
    'BALANCED': {'block': 0.55, 'pass': 0.30, 'no_face_action': 'REVIEW',
                 'disagree_force_review': 0.35, 'min_conf_to_override': 0.5},
    'LENIENT':  {'block': 0.70, 'pass': 0.45, 'no_face_action': 'REVIEW',
                 'disagree_force_review': 0.40, 'min_conf_to_override': 0.5},
}

# 8 特征的人类可读描述(合规审计用)
RISK_LABELS = {
    'F1': '面部边界噪声不一致(疑似换脸接缝)',
    'F2': '分块噪声方差不一致',
    'F3': '频谱指纹异常(FFT 峰值)',
    'F4': '高频频谱斜率异常',
    'F5': '跨通道 PRNU 相关丢失(合成传感器签名)',
    'F6': 'DCT 8x8 块网格伪影(压缩篡改)',
    'F7': '色彩断层/饱和度不连续',
    'F8': '直方图总变分异常',
}


def derive_risk_factors(contributions, faces_found, disagreement, expect_face):
    """从取证贡献(正=fake倾向)派生人类可读风险因素列表。"""
    factors = []
    if contributions:
        # 正贡献(>0.03)按绝对值降序
        pos = [(k, c) for k, c in contributions.items()
               if c is not None and c > 0.03]
        pos.sort(key=lambda x: -abs(x[1]))
        for k, c in pos:
            factors.append(f"{k} {RISK_LABELS.get(k, k)} (贡献={c:+.3f})")
    if expect_face and faces_found == 0:
        factors.append("ID/自拍照未检出人脸")
    if faces_found > 1:
        factors.append(f"检出多张人脸({faces_found}个,单申请人 KYC 异常)")
    if disagreement > 0.30:
        factors.append(f"取证/深度分支分歧(={disagreement:.2f})")
    return factors


def decide(forensic_score, deep_prob=None, faces_found=0, disagreement=0.0,
           contributions=None, expect_face=True, preset='BALANCED',
           block_threshold=None, pass_threshold=None, alpha=0.6,
           score=None, confidence=None):
    """
    :return: {decision, score, confidence, risk_factors, threshold_used,
              no_face, disagreement}
    """
    preset = STRICTNESS_PRESETS.get(preset, STRICTNESS_PRESETS['BALANCED'])
    block_t = block_threshold if block_threshold is not None else preset['block']
    pass_t = pass_threshold if pass_threshold is not None else preset['pass']

    # 1. 融合(若未外部给定 score)
    f = fuse(forensic_score, deep_prob, alpha=alpha)
    final_score = score if score is not None else f['score']
    final_conf = confidence if confidence is not None else f['confidence']
    real_disagree = disagreement if disagreement else f['disagreement']

    risk_factors = derive_risk_factors(contributions or {}, faces_found,
                                       real_disagree, expect_face)
    min_conf = preset['min_conf_to_override']

    # 2. 无人脸规则(KYC 信号)
    # 注:人脸检测器(Haar)对侧脸/小脸召回有限,强制 REVIEW/BLOCK 会误杀
    # 大量真实客户。改为:仅在 risk_factors 标注供审计,仍按 score 标准分层,
    # 由 STRICT 预设的可选 no_face_action 在低置信时兜底转人工。
    if expect_face and faces_found == 0:
        # 低置信 + STRICT → REVIEW(兜底,避免无脸又无判别力的图直接放行)
        if final_conf < preset['min_conf_to_override'] and preset['no_face_action'] == 'BLOCK':
            return _wrap('REVIEW', final_score, final_conf, risk_factors,
                         block_t, pass_t, real_disagree, True)
        # 其余仍走标准分层(下方),no_face 已记入 risk_factors

    # 3. 分歧规则:分支分歧大时的处理
    if real_disagree > preset['disagree_force_review']:
        # 深度模型极有信心(|p-0.5|>=0.4)→ 信任深度模型,直接判定(不因分歧拖入人工)
        # 这避免"深度模型 0.99 判 fake 但取证分低"的换脸图被无谓转人工。
        if deep_prob is not None and abs(deep_prob - 0.5) >= 0.4:
            if deep_prob >= block_t:
                decision = 'BLOCK'
            elif deep_prob <= pass_t:
                decision = 'PASS'
            else:
                decision = 'REVIEW'
            return _wrap(decision, final_score, final_conf, risk_factors,
                         block_t, pass_t, real_disagree, expect_face and faces_found == 0)
        # 深度模型不坚定 + 高置信 → 按融合分判
        if final_score >= block_t and final_conf >= min_conf:
            decision = 'BLOCK'
        elif final_score <= pass_t and final_conf >= min_conf:
            decision = 'PASS'
        else:
            decision = 'REVIEW'  # 分歧大 + 不确定 → 转人工
        return _wrap(decision, final_score, final_conf, risk_factors,
                     block_t, pass_t, real_disagree, expect_face and faces_found == 0)

    # 4. 标准分层
    if final_score >= block_t:
        decision = 'BLOCK'
    elif final_score <= pass_t:
        decision = 'PASS'
    else:
        decision = 'REVIEW'
    return _wrap(decision, final_score, final_conf, risk_factors,
                 block_t, pass_t, real_disagree, expect_face and faces_found == 0)


def _wrap(decision, score, conf, risk_factors, block_t, pass_t, disagree, no_face=False):
    return {
        'decision': decision, 'score': float(score), 'confidence': float(conf),
        'risk_factors': risk_factors,
        'threshold_used': {'block': block_t, 'pass': pass_t},
        'no_face': bool(no_face), 'disagreement': float(disagree),
    }
