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
    ts = np.unique(np.concatenate([genuine, impostor, [np.inf]]))
    n_g, n_i = len(genuine), len(impostor)
    fa = n_i - np.searchsorted(np.sort(impostor), ts, side="left")  # 정수 개수로 계산해 동점 처리를 정확히
    fr = np.searchsorted(np.sort(genuine), ts, side="left")
    k = int(np.argmin(np.abs(fa * n_g - fr * n_i)))
    return float((fa[k] / n_i + fr[k] / n_g) / 2), float(ts[k])
