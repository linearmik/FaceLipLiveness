# ④ 립리딩 폴백: 입 벌림 비율(MAR) 시계열 규칙 판정
# 학습 모델이 없거나 성능이 부족할 때 1차 방어. 무슨 단어인지는 맞히지 못하고,
# "단어가 뜬 구간마다 그 단어 음절 수만큼 입을 열었다 닫았는가"만 본다 (1 ~ 음절 수 + extra_peaks 회). 사진/정지 영상, 말하지 않는 영상, 구간이 어긋난 녹화 영상을 거른다
# 입력 lip_lm: (T, 40, 2) 정규화 좌표 (입 중심 원점, 눈 거리 1), 인덱스 순서는 preprocess.geometry.LIP_IDX
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# LIP_IDX 안에서의 위치: 13 윗입술 안쪽, 14 아랫입술 안쪽, 78 / 308 안쪽 입꼬리
UPPER_INNER, LOWER_INNER, CORNER_L, CORNER_R = 1, 2, 8, 26

DEFAULT_MAR = {"smooth": 3, "min_range": 0.10, "min_prominence": 0.05, "extra_peaks": 1}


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


def find_peaks(x: np.ndarray, min_prominence: float) -> list[int]:
    # 입 열림 위치: 극댓값 중 돌출도(양쪽으로 더 높은 점을 만나기 전까지의 최저점 중 높은 쪽과의 차)가
    # min_prominence 이상인 것. 영상 맨 앞/끝 프레임은 봉우리로 보지 않는다
    x = np.asarray(x, dtype=np.float64)
    out = []
    for i in range(1, len(x) - 1):
        if not (x[i] >= x[i - 1] and x[i] > x[i + 1]):
            continue
        j = i
        while j > 0 and x[j - 1] <= x[i]:
            j -= 1
        k = i
        while k < len(x) - 1 and x[k + 1] <= x[i]:
            k += 1
        if x[i] - max(x[j:i + 1].min(), x[i:k + 1].min()) >= min_prominence:
            out.append(i)
    return out


def count_peaks(x: np.ndarray, min_prominence: float) -> int:
    return len(find_peaks(x, min_prominence))


@dataclass
class MarSegment:
    range: float      # 구간 안 MAR 최댓값 - 최솟값 (움직임 크기)
    peaks: int        # 입 열림 횟수
    passed: bool
    peak_frames: list[int] = field(default_factory=list)   # 입 열림 위치 (전체 시계열 기준 프레임)


def _judge(rng: float, peaks: list[int], c: dict, n_syllables: int) -> bool:
    # 음절이 이어지면 입이 다 닫히지 않아 봉우리가 합쳐질 수 있으므로 아래는 1회만 요구한다
    return rng >= c["min_range"] and 1 <= len(peaks) <= n_syllables + c["extra_peaks"]


def check_segment(mar: np.ndarray, cfg: dict | None = None, n_syllables: int = 1) -> MarSegment:
    # 잘라 둔 한 구간만으로 판정 (구간 경계에 걸친 열림은 놓칠 수 있어 인증에는 check_segments 를 쓴다)
    c = {**DEFAULT_MAR, **(cfg or {})}
    x = _smooth(np.asarray(mar, dtype=np.float64), int(c["smooth"]))
    if len(x) < 3:
        return MarSegment(0.0, 0, False)
    rng = float(x.max() - x.min())
    peaks = find_peaks(x, c["min_prominence"])
    return MarSegment(rng, len(peaks), _judge(rng, peaks, c, n_syllables), peaks)


def mouth_openings(mar: np.ndarray, cfg: dict | None = None) -> list[int]:
    # 전체 시계열에서 입 열림 프레임 위치 (평활화 후 봉우리)
    c = {**DEFAULT_MAR, **(cfg or {})}
    return find_peaks(_smooth(np.asarray(mar, dtype=np.float64), int(c["smooth"])), c["min_prominence"])


def check_segments(mar: np.ndarray, spans: list[tuple[int, int]], cfg: dict | None = None,
                   syllables: list[int] | None = None) -> list[MarSegment]:
    # 단어 구간 여러 개: 봉우리는 전체 시계열에서 찾고, 봉우리 위치가 속한 구간에 센다.
    # 입이 가장 크게 벌어진 순간이 구간 경계 근처여도 놓치지 않는다. spans: [(시작 프레임, 끝 프레임), ...]
    # syllables: 구간별 단어 음절 수 (없으면 1음절)
    c = {**DEFAULT_MAR, **(cfg or {})}
    x = _smooth(np.asarray(mar, dtype=np.float64), int(c["smooth"]))
    peaks = mouth_openings(mar, c)
    out = []
    for (a, b), n_syl in zip(spans, syllables or [1] * len(spans)):
        a, b = max(0, a), min(len(x), b)
        if b - a < 3:
            out.append(MarSegment(0.0, 0, False))
            continue
        seg = x[a:b]
        rng = float(seg.max() - seg.min())
        mine = [p for p in peaks if a <= p < b]
        out.append(MarSegment(rng, len(mine), _judge(rng, mine, c, n_syl), mine))
    return out
