# ② 얼굴 인식 추론 진입점 (docs/interface.md 4장)
from __future__ import annotations

import numpy as np

from src.common.types import FaceScore


def embed(aligned_faces: list[np.ndarray]) -> np.ndarray:
    raise NotImplementedError


def enroll(user_id: str, aligned_faces: list[np.ndarray]) -> None:
    raise NotImplementedError


def verify(user_id: str, aligned_faces: list[np.ndarray]) -> FaceScore:
    raise NotImplementedError
