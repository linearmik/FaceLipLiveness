# ② 얼굴 인식 추론 진입점 (docs/interface.md 4장)
# 실제 로직은 matcher.py / model.py 에 있고, 여기서는 문서 규격 함수만 노출한다.
from __future__ import annotations

import numpy as np

from src.common.types import FaceScore
from src.face import matcher
from src.face.model import embed as _embed


def embed(aligned_faces: list[np.ndarray]) -> np.ndarray:
    """정렬된 112x112 BGR 얼굴 목록 -> (N, 512) float32, L2 정규화."""
    return _embed(aligned_faces)


def enroll(user_id: str, aligned_faces: list[np.ndarray]) -> None:
    """품질 프레임으로 템플릿을 만들어 DB에 저장한다 (원본 이미지는 저장하지 않음)."""
    matcher.enroll(user_id, aligned_faces)


def verify(user_id: str, aligned_faces: list[np.ndarray]) -> FaceScore:
    """등록된 사용자와 1:1 비교한다. 임계값은 configs/thresholds.yaml 에서 읽는다."""
    return matcher.verify(user_id, aligned_faces)


def identify(aligned_faces: list[np.ndarray], top_k: int = 5) -> list[tuple[str, float]]:
    """등록된 사용자 중 가장 비슷한 top_k 명을 (user_id, 유사도) 목록으로 반환한다."""
    return matcher.identify(aligned_faces, top_k)