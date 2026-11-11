# ② 얼굴 인식 검증셋 평가: 동일인/타인 쌍 유사도로 EER, 임계값(face_thr) 산출
from __future__ import annotations

from src.common.metrics import eer


def evaluate(genuine_sims, impostor_sims) -> dict:
    e, thr = eer(genuine_sims, impostor_sims)
    return {"eer": e, "threshold": thr}
