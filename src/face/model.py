# ② 얼굴 인식 모델 정의 (임베딩 추출기), 설정은 configs/face.yaml
from __future__ import annotations

import numpy as np


class FaceEmbedder:
    """정렬된 얼굴 112x112 BGR -> L2 정규화된 (N, 512) float32 임베딩."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def __call__(self, aligned_faces: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError("얼굴 인식 모델 로딩/추론 (황유림)")
