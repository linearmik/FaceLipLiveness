# ④ 립리딩 폴백: 입 벌림 비율(MAR) 시계열 규칙 판정
# 학습 모델이 없거나 성능이 부족할 때 1차 방어. 무슨 숫자인지는 맞히지 못하고,
# "숫자가 뜬 구간마다 한 음절(입 열림-닫힘)을 말했는가"만 본다. 사진/정지 영상, 말하지 않는 영상, 구간이 어긋난 녹화 영상을 거른다
# 입력 lip_lm: (T, 40, 2) 정규화 좌표 (입 중심 원점, 눈 거리 1), 인덱스 순서는 preprocess.geometry.LIP_IDX
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# LIP_IDX 안에서의 위치: 13 윗입술 안쪽, 14 아랫입술 안쪽, 78 / 308 안쪽 입꼬리
UPPER_INNER, LOWER_INNER, CORNER_L, CORNER_R = 1, 2, 8, 26

DEFAULT_MAR = {"smooth": 3, "min_range": 0.10, "min_prominence": 0.05, "max_peaks": 2}


def mar_series(lip_lm: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    # (T,) 세로 벌림 / 가로 폭. 얼굴 추적이 끊긴 프레임은 앞뒤 값으로 선형 보간
    lm = np.asarray(lip_lm, dtype=np.float64)
    height = np.linalg.norm(lm[:, UPPER_INNER] - lm[:, LOWER_INNER], axis=-1)
    width = np.linalg.norm(lm[:, CORNER_L] - lm[:, CORNER_R], axis=-1)
    mar = height / np.maximum(width, 1e-6)
    ok = np.ones(len(mar), bool) if valid is None else np.asarray(valid, bool) & (width > 1e-6)
    if ok.sum() == 0:
        return np.zeros_like(mar)
    if not ok.all():
        t = np.arange(len(mar))
        mar = np.interp(t, t[ok], mar[ok])
    return mar


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    return np.convolve(np.pad(x, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def count_peaks(x: np.ndarray, min_prominence: float) -> int:
    # 입 열림 횟수: 극댓값 중 양쪽 골짜기보다 min_prominence 이상 높은 것
    n = 0
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] > x[i + 1]:
            left, right = x[: i + 1].min(), x[i:].min()
            if x[i] - max(left, right) >= min_prominence:
                n += 1
    return n


@dataclass
class MarSegment:
    range: float      # 구간 안 MAR 최댓값 - 최솟값 (움직임 크기)
    peaks: int        # 입 열림 횟수
    passed: bool


def check_segment(mar: np.ndarray, cfg: dict | None = None) -> MarSegment:
    # 한 숫자 구간: 움직임이 충분하고 입 열림이 1 ~ max_peaks 번이면 통과 (한국어 숫자는 단음절)
    c = {**DEFAULT_MAR, **(cfg or {})}
    x = _smooth(np.asarray(mar, dtype=np.float64), int(c["smooth"]))
    if len(x) < 3:
        return MarSegment(0.0, 0, False)
    rng = float(x.max() - x.min())
    peaks = count_peaks(x, c["min_prominence"])
    return MarSegment(rng, peaks, rng >= c["min_range"] and 1 <= peaks <= c["max_peaks"])
