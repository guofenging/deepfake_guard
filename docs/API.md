# deepfake_guard HTTP API

Base URL: `http://<host>:8000`

所有接口返回 JSON。错误时返回 `{"detail": "<msg>"}` + 对应 HTTP 状态码。

## 1. 健康检查

```
GET /health
```

**响应**
```json
{
  "status": "ok",
  "model_loaded": true,
  "weights": "/app/weights/deepfake_guard_best.pth",
  "preset": "STRICT",
  "forensic_calibrated": true
}
```

## 2. 列出决策预设

```
GET /presets
```

**响应**
```json
{
  "presets": {
    "STRICT":   {"block": 0.50, "pass": 0.25, "no_face_action": "BLOCK", ...},
    "BALANCED": {"block": 0.55, "pass": 0.30, ...},
    "LENIENT":  {"block": 0.70, "pass": 0.45, ...}
  },
  "default": "STRICT"
}
```

## 3. 单图检测(multipart 上传)

```
POST /detect
Content-Type: multipart/form-data
```

**参数**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | file | 是 | 图片文件(jpg/png/bmp/webp) |
| `preset` | string | 否 | STRICT / BALANCED / LENIENT,默认服务配置 |

**请求示例**
```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@photo.jpg" \
  -F "preset=STRICT"
```

**响应**
```json
{
  "image_id": "photo.jpg",
  "decision": "BLOCK",
  "is_fake": true,
  "confidence": 0.117,
  "score": 0.851,
  "risk_factors": [
    "F4 高频频谱斜率异常 (贡献=+0.281)",
    "取证/深度分支分歧(=0.83)"
  ],
  "faces": [{"x": 120, "y": 80, "w": 200, "h": 200}],
  "latency_ms": 184.3,
  "details": {
    "forensic_score": 0.142,
    "deep_prob": 0.9765,
    "deep_used": true,
    "fusion": {"alpha_used": 0.85, "disagreement": 0.835},
    "threshold_used": {"block": 0.5, "pass": 0.25},
    "forensic_features": {
      "F1": 0.1195, "F2": 0.4676, "F3": 70.55, "F4": 1.4958,
      "F5": 0.0, "F6": 2.0858, "F7": 0.0006, "F8": -1.1648
    }
  }
}
```

## 4. 单图检测(base64)

适合后端服务直接调用,无需 multipart。

```
POST /detect/base64
Content-Type: application/json
```

**请求体**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQ...",
  "preset": "STRICT"
}
```

`image` 支持纯 base64 或 `data:image/...;base64,...` 两种格式。

**响应**:同 `/detect`。

## 5. 批量检测

```
POST /detect/batch
Content-Type: multipart/form-data
```

**参数**

| 字段 | 类型 | 说明 |
|---|---|---|
| `files` | file[] | 多个图片文件(单次最多 64 张) |
| `preset` | string | 决策预设 |

**请求示例**
```bash
curl -X POST http://localhost:8000/detect/batch \
  -F "files=@a.jpg" -F "files=@b.jpg" \
  -F "preset=STRICT"
```

**响应**
```json
{
  "summary": {
    "total": 2,
    "pass": 1,
    "block": 1,
    "review": 0,
    "errors": 0
  },
  "results": [
    {"image_id": "a.jpg", "decision": "PASS", "score": 0.20, ...},
    {"image_id": "b.jpg", "decision": "BLOCK", "score": 0.85, ...}
  ]
}
```

## 响应字段说明

| 字段 | 类型 | 说明 |
|---|---|---|
| `decision` | string | **PASS**(放行)/ **BLOCK**(拦截)/ **REVIEW**(转人工) |
| `is_fake` | bool | `decision == "BLOCK"`(向后兼容) |
| `score` | float | 综合 fake 概率 [0,1],越高越像伪造 |
| `confidence` | float | 决策置信度 [0,1](考虑分支分歧) |
| `risk_factors` | string[] | 可审计风险因素(哪些取证特征异常、分歧、无人脸等) |
| `faces` | object[] | 检出人脸框 `{x,y,w,h}` |
| `latency_ms` | float | 处理耗时(毫秒) |
| `details.forensic_score` | float | 取证分支分数 |
| `details.deep_prob` | float\|null | 深度模型 P(fake);null 表示仅取证模式 |
| `details.forensic_features` | object | 8 维取证特征原始值(F1-F8) |

## 错误码

| HTTP | 说明 |
|---|---|
| 400 | 图片无法解码 / 未知 preset |
| 413 | 图片超过 `DG_MAX_IMAGE_BYTES` |
| 500 | 检测内部错误(见服务日志) |

## 集成建议(KYC 流程)

1. 客户提交证件照/自拍 → 调用 `POST /detect`(preset=STRICT)
2. `decision=PASS` → 进入人脸比对
3. `decision=BLOCK` → 拒绝(附 risk_factors 作为拒绝理由)
4. `decision=REVIEW` → 转人工复核(带 score + risk_factors)
5. `risk_factors` 含"未检出人脸" → 提示客户重新提交清晰照片

## 限制

- 单图最大 20MB(可调 `DG_MAX_IMAGE_BYTES`)
- 批量单次最多 64 张
- CPU 推理单图 ~200ms,并发受 worker 数限制(`--workers`)
- 详见 [METRICS.md](METRICS.md) 的已知缺陷
