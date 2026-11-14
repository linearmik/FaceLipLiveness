"""buffalo_l 얼굴 인식 모델 로더와 임베딩 추출."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model

from src.face.config import load_config, PROJECT_ROOT

EMBED_DIM = 512


@lru_cache(maxsize=1)
def _load_recognizer():
    cfg = load_config()
    root = (PROJECT_ROOT / cfg["paths"]["insightface_root"]).resolve()  # 실행 위치와 상관없이 프로젝트 기준
    # buffalo_l 패키지를 <프로젝트>/models/buffalo_l 에서 찾는다 (download_models.py 와 같은 위치, 없으면 자동으로 받음)
    # FaceAnalysis 는 검출 모델이 반드시 있어야 해서 detection 도 함께 불러온다 (정렬은 전처리에서 이미 함)
    app = FaceAnalysis(name="buffalo_l", root=str(root),
                       allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1)
    return app.models["recognition"]


def embed(aligned_faces: list[np.ndarray]) -> np.ndarray:
    """정렬된 112x112 BGR 얼굴 목록 -> (N, 512) float32, L2 정규화."""
    if not aligned_faces:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    rec = _load_recognizer()
    out = np.zeros((len(aligned_faces), EMBED_DIM), dtype=np.float32)
    for i, face in enumerate(aligned_faces):
        feat = rec.get_feat(face)  # (1, 512), 내부에서 BGR 입력을 그대로 처리
        out[i] = np.asarray(feat, dtype=np.float32).reshape(-1)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-12)
