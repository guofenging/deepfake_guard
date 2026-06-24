# deepfake_guard

**KYC 身份认证 Deepfake 照片检测服务** —— 拦截客户用换脸 / AI 生成照片冒充真人通过身份认证。

双分支架构(轻量 Mobilenet 深度模型 + 8 维零训练取证特征)+ 分层决策(PASS / BLOCK / REVIEW),提供可审计的风险因素,适配金融 / 合规级 KYC 场景。

## 目录结构

```
deepfake_guard/
├── deepfake_guard/          # 核心 Python 包
│   ├── inference.py         # DeepfakeDetector 推理类(API/CLI 共用)
│   ├── model.py             # 双分支模型(mobilenet_v3_small + 频域 CNN)
│   ├── forensic.py          # 8 维取证特征 + 校准先验
│   ├── decision.py          # PASS/BLOCK/REVIEW 分层决策 + risk_factors
│   ├── face.py              # YuNet 人脸检测(+ Haar 回退)
│   ├── augment.py           # 对抗增强(训练用)
│   ├── fusion.py            # 取证 + 深度融合
│   ├── utils.py             # IO / DSP 工具
│   ├── forensic_priors_calibrated.json  # 校准先验(真实人脸统计)
│   └── face_detection_yunet_2023mar.onnx # YuNet 模型
├── app/
│   └── server.py            # FastAPI HTTP 服务
├── scripts/                 # CLI 工具(训练/评估/数据/检测)
│   ├── detect.py            # 单图/批量检测 + 可视化
│   ├── train.py             # 训练(两 crop + aux + 热图)
│   ├── calibrate.py         # 取证先验校准
│   ├── eval_production.py   # 生产指标评估(FAR/FRR)
│   ├── prepare_kyc.py       # KYC 数据集构建
│   └── ...
├── weights/                 # 模型权重
│   └── deepfake_guard_best.pth
├── docs/                    # 文档
│   ├── API.md               # HTTP API 说明
│   └── METRICS.md           # 指标 / 缺陷 / 局限
├── Dockerfile               # 生产镜像(slim + CPU torch)
├── docker-compose.yml       # 编排
├── requirements.txt         # 运行时依赖
└── requirements-training.txt# 训练额外依赖
```

## 快速开始(Docker)

```bash
# 构建并启动
docker compose up -d --build

# 健康检查
curl http://localhost:8000/health

# 检测一张图
curl -X POST http://localhost:8000/detect \
  -F "file=@/path/to/photo.jpg" \
  -F "preset=STRICT"
```

服务文档(Swagger UI):http://localhost:8000/docs

### 国内网络加速构建(可选)

Dockerfile 默认走 PyPI / PyTorch 官方源。国内网络拉 `torch` 较慢时,可不经修改文件、直接用 `--build-arg` 切换镜像源:

```bash
docker build \
  --build-arg TORCH_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu \
  --build-arg PIP_INDEX_ARGS="--index-url https://pypi.tuna.tsinghua.edu.cn/simple" \
  -t deepfake-guard .

# 用 compose 时需在 docker-compose.yml 的 build.args 下声明同名参数,
# 或直接用上面的 docker build 构建出镜像后,compose 中指定 image: deepfake-guard
```

> 仅构建期生效,不影响镜像内默认行为;留空即走官方源。

## 本地运行(无需 Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 启动 API
uvicorn app.server:app --host 0.0.0.0 --port 8000

# 或 CLI 检测
python scripts/detect.py photo.jpg --weights weights/deepfake_guard_best.pth --preset STRICT
```

## 配置(环境变量)

| 变量 | 默认 | 说明 |
|---|---|---|
| `DG_WEIGHTS` | `weights/deepfake_guard_best.pth` | 模型权重路径 |
| `DG_PRESET` | `STRICT` | 默认决策预设(STRICT/BALANCED/LENIENT) |
| `DG_MAX_SIZE` | `512` | 输入图短边上限(px) |
| `DG_DEVICE` | `cpu` | 推理设备(cpu/mps/cuda) |
| `DG_MAX_IMAGE_BYTES` | `20971520` | 单图最大字节(20MB) |

## 决策预设

| 预设 | block 阈值 | pass 阈值 | 适用 |
|---|---|---|---|
| **STRICT** | 0.50 | 0.25 | 金融/强合规(推荐) |
| BALANCED | 0.55 | 0.30 | 默认 |
| LENIENT | 0.70 | 0.45 | 体验优先 |

详见 [docs/METRICS.md](docs/METRICS.md)。

## 训练 / 重新校准

> 数据集 `data_kyc/` 体积较大,未纳入仓库(见 `.gitignore`)。下方 `prepare_kyc.py` 会从零构建数据集目录。

```bash
pip install -r requirements-training.txt

# 1. 构建 KYC 数据集(真实人脸 + FLUX/SDXL/换脸 + 风景)
python scripts/prepare_kyc.py --out ./data_kyc

# 2. 校准取证先验(在真实人脸上统计)
python scripts/calibrate.py --real-dir data_kyc/train/real --n 1200

# 3. 训练(两 crop + 对抗增强)
python -m deepfake_guard.train --data ./data_kyc/train --epochs 3 \
    --out ./weights --no-aux --no-heatmap --max-per-class 1800

# 4. 评估生产指标
python scripts/eval_production.py --weights weights/deepfake_guard_best.pth \
    --test-root data_kyc/test --all-presets
```

## 性能

- **延迟**:单图 110-280ms(CPU,two_crop 推理),<500ms 达标
- **模型**:1.29M 参数(mobilenet_v3_small + 频域小 CNN)
- **镜像**:约 1.8GB(slim + CPU torch)

## 文档

- [HTTP API 说明](docs/API.md)
- [系统指标 / 缺陷 / 局限](docs/METRICS.md)
