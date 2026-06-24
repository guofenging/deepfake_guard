"""deepfake_guard HTTP API 服务(FastAPI)。

接口:
  GET  /health            健康检查
  GET  /presets           列出决策预设
  POST /detect            单图检测(multipart 上传)
  POST /detect/base64     单图检测(base64 JSON)
  POST /detect/batch      批量检测(multipart 多文件)

启动:
  uvicorn app.server:app --host 0.0.0.0 --port 8000
"""
import os
import sys
import base64
import logging
from typing import List, Optional

# 项目根加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from deepfake_guard import DeepfakeDetector, STRICTNESS_PRESETS

logger = logging.getLogger("deepfake_guard")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------- 配置(环境变量) ----------
WEIGHTS = os.environ.get("DG_WEIGHTS", "weights/deepfake_guard_best.pth")
DEFAULT_PRESET = os.environ.get("DG_PRESET", "STRICT")
MAX_SIZE = int(os.environ.get("DG_MAX_SIZE", "512"))
DEVICE = os.environ.get("DG_DEVICE", "cpu")
MAX_IMAGE_BYTES = int(os.environ.get("DG_MAX_IMAGE_BYTES", str(20 * 1024 * 1024)))  # 20MB

app = FastAPI(
    title="deepfake_guard API",
    description="KYC 身份认证 deepfake 照片检测服务(换脸 + AI 生成图)",
    version="1.0.0",
)

# 单例检测器(启动时加载权重)
_detector: Optional[DeepfakeDetector] = None


def get_detector(preset: str = DEFAULT_PRESET) -> DeepfakeDetector:
    global _detector
    # 预设变化时重建(权重/模型不变,仅决策参数变)
    if _detector is None or _detector.preset != preset:
        _detector = DeepfakeDetector(
            weights_path=WEIGHTS, device=DEVICE, max_size=MAX_SIZE,
            two_crop=True, preset=preset, expect_face=True,
            verbose=False)
    return _detector


def decode_upload(file: UploadFile) -> np.ndarray:
    """上传文件 -> BGR 数组。"""
    raw = file.file.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"图片过大({len(raw)} bytes > {MAX_IMAGE_BYTES})")
    arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "无法解码图片(格式不支持)")
    return bgr


def decode_base64(b64: str) -> np.ndarray:
    """data:image/...;base64,... 或纯 base64 -> BGR 数组。"""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64)
    except Exception:
        raise HTTPException(400, "base64 解码失败")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "图片过大")
    arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "无法解码图片")
    return bgr


# ---------- 接口 ----------
@app.get("/health")
def health():
    """健康检查 + 模型加载状态。"""
    det = get_detector()
    return {
        "status": "ok",
        "model_loaded": det.model is not None,
        "weights": WEIGHTS,
        "preset": det.preset,
        "forensic_calibrated": os.path.exists(
            os.path.join(os.path.dirname(__file__), "..", "deepfake_guard",
                         "forensic_priors_calibrated.json")),
    }


@app.get("/presets")
def presets():
    """列出可用决策预设及阈值。"""
    return {"presets": STRICTNESS_PRESETS, "default": DEFAULT_PRESET}


@app.post("/detect")
def detect(file: UploadFile = File(...),
           preset: str = Form(DEFAULT_PRESET)):
    """单图检测(multipart 上传)。

    返回 decision(PASS/BLOCK/REVIEW)、score、confidence、risk_factors 等。
    """
    if preset not in STRICTNESS_PRESETS:
        raise HTTPException(400, f"未知 preset: {preset}")
    bgr = decode_upload(file)
    det = get_detector(preset)
    try:
        result = det.detect(bgr, image_id=file.filename)
    except Exception as e:
        logger.exception("detect error")
        raise HTTPException(500, f"检测失败: {e}")
    return JSONResponse(result)


class Base64Request(BaseModel):
    image: str  # base64 或 data URI
    preset: str = DEFAULT_PRESET


@app.post("/detect/base64")
def detect_base64(req: Base64Request):
    """单图检测(base64 JSON),适合后端直接调用。"""
    if req.preset not in STRICTNESS_PRESETS:
        raise HTTPException(400, f"未知 preset: {req.preset}")
    bgr = decode_base64(req.image)
    det = get_detector(req.preset)
    try:
        result = det.detect(bgr)
    except Exception as e:
        logger.exception("detect_base64 error")
        raise HTTPException(500, f"检测失败: {e}")
    return JSONResponse(result)


@app.post("/detect/batch")
def detect_batch(files: List[UploadFile] = File(...),
                 preset: str = Form(DEFAULT_PRESET)):
    """批量检测(multipart 多文件)。返回每图结果 + 汇总。"""
    if preset not in STRICTNESS_PRESETS:
        raise HTTPException(400, f"未知 preset: {preset}")
    if len(files) > 64:
        raise HTTPException(400, "单次最多 64 张")
    det = get_detector(preset)
    results = []
    for f in files:
        try:
            bgr = decode_upload(f)
            r = det.detect(bgr, image_id=f.filename)
            results.append(r)
        except HTTPException as e:
            results.append({"image_id": f.filename, "error": e.detail, "code": e.status_code})
        except Exception as e:
            results.append({"image_id": f.filename, "error": str(e)})
    summary = {
        "total": len(results),
        "pass": sum(1 for r in results if r.get("decision") == "PASS"),
        "block": sum(1 for r in results if r.get("decision") == "BLOCK"),
        "review": sum(1 for r in results if r.get("decision") == "REVIEW"),
        "errors": sum(1 for r in results if "error" in r),
    }
    return {"summary": summary, "results": results}


@app.on_event("startup")
def _startup():
    """启动时预加载模型。"""
    get_detector()
    logger.info(f"deepfake_guard 服务就绪,weights={WEIGHTS}, preset={DEFAULT_PRESET}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=False)
