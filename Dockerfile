# deepfake_guard 生产镜像(CPU 推理 + FastAPI)
# 多阶段构建:builder 装依赖(含编译),runtime 仅拷贝 wheel,镜像更小

# ---------- Stage 1: builder ----------
FROM python:3.10-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 可选:网络不佳时用 --build-arg 切换镜像源,例如:
#   docker build \
#     --build-arg TORCH_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu \
#     --build-arg PIP_INDEX_ARGS="--index-url https://pypi.tuna.tsinghua.edu.cn/simple" .
# 默认 TORCH_INDEX_URL 指向官方 CPU 源、PIP_INDEX_ARGS 留空 = 走官方 PyPI
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG PIP_INDEX_ARGS=

# CPU torch 需要的系统库(编译/运行)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# 先装 torch(CPU 版,从 PyPI 官方 CPU 轮子)+ torchvision
# 使用 CPU-only index 避免 CUDA 依赖,镜像小 ~1.5GB
# 同时 pin numpy<2:torch 2.2 不兼容 numpy 2.x,提前钉死避免被 torch 拉成 2.x 后再被 requirements 降级
RUN pip install --index-url ${TORCH_INDEX_URL} \
    "numpy<2" torch==2.2.2 torchvision==0.17.2

# 其余依赖(传 PIP_INDEX_ARGS 透传镜像源参数;留空则走官方 PyPI)
COPY requirements.txt .
RUN pip install ${PIP_INDEX_ARGS} -r requirements.txt

# ---------- Stage 2: runtime ----------
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Shanghai

# 运行时系统库(opencv 需要 libGL/libglib)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 从 builder 拷贝已装依赖
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn

WORKDIR /app

# 拷贝项目代码
COPY deepfake_guard/ ./deepfake_guard/
COPY app/ ./app/
COPY weights/ ./weights/

# 环境变量默认值(可被 docker run -e 覆盖)
ENV DG_WEIGHTS=/app/weights/deepfake_guard_best.pth \
    DG_PRESET=STRICT \
    DG_MAX_SIZE=512 \
    DG_DEVICE=cpu \
    DG_MAX_IMAGE_BYTES=20971520

EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health',timeout=5); sys.exit(0)" || exit 1

# 启动 API 服务(2 worker,CPU 推理够用;按需调整)
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
