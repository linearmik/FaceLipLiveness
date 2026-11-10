# 생체인증 지표, 점수는 높을수록 본인
from __future__ import annotations

import numpy as np


def far_frr(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[float, float]:
    far = float(np.mean(np.asarray(impostor) >= threshold)) if len(impostor) else 0.0
    frr = float(np.mean(np.asarray(genuine) < threshold)) if len(genuine) else 0.0
    return far, frr


def eer(genuine, impostor) -> tuple[float, float]:
    # 반환: (EER, 그때의 임계값)
    genuine, impostor = np.asarray(genuine, float), np.asarray(impostor, float)
    if not len(genuine) or not len(impostor):
        return float("nan"), float("nan")
    best = (np.inf, 0.0, 0.0)
    for t in np.unique(np.concatenate([genuine, impostor, [np.inf]])):
        far, frr = far_frr(genuine, impostor, t)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2, t)
    return float(best[1]), float(best[2])
