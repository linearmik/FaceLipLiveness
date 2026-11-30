# 입-소리 동기 검사: 입 벌림(입술 안쪽 13, 14번 점)과 소리 크기가 같이 움직이는지 상관으로 확인
from __future__ import annotations

import numpy as np

from src.voice.audio import crop


def mouth_opening(lip_lm: np.ndarray) -> np.ndarray:
    return lip_lm[:, 2, 1] - lip_lm[:, 1, 1]


def loudness(audio: np.ndarray, sr: int, offset_sec: float, n_frames: int, fps: float) -> np.ndarray:
    # 영상 프레임마다 그 1/fps 초 동안의 소리 크기 (로그 RMS)
    seg = crop(audio, sr, offset_sec, 0.0)
    pad = max(0, int(round(offset_sec * sr)))  # 소리가 영상보다 늦게 시작한 만큼 앞을 0으로 채움
    seg = np.concatenate([np.zeros(pad, np.float32), seg])
    hop = sr / fps
    out = np.zeros(n_frames, np.float32)
    for k in range(n_frames):
        a, b = int(k * hop), int((k + 1) * hop)
        w = seg[a:b]
        out[k] = np.log(np.sqrt(np.mean(w ** 2)) + 1e-5) if len(w) else np.log(1e-5)
    return out


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    return np.convolve(x, np.ones(k) / k, "same") if len(x) >= k else x


def sync_score(lip_lm: np.ndarray, valid: np.ndarray, fps: float, audio: np.ndarray, sr: int, offset_sec: float,
               start_sec: float = 0.0, max_lag: int = 5, mode: str = "level", active_only: bool = False,
               lag_range: tuple[int, int] | None = None) -> tuple[float, int]:
    # 반환: (최대 상관계수, 그때의 어긋남 프레임 수)
    # mode="level": 입 벌림 크기와 소리 크기 / "delta": 프레임 간 변화량끼리 (음절 단위로 같이 움직이는지)
    # active_only: 소리가 나거나 입이 움직이는 프레임만 비교 (조용한 구간끼리 맞아서 점수가 오르는 것을 막음)
    op = mouth_opening(lip_lm).astype(np.float64)
    ld = loudness(audio, sr, offset_sec, len(op), fps).astype(np.float64)
    if mode == "delta":
        op, ld = np.diff(_smooth(op), prepend=op[0]), np.diff(_smooth(ld), prepend=ld[0])
    elif mode != "level":
        raise ValueError(f"mode 는 level, delta 중 하나: {mode}")
    s = int(start_sec * fps)
    raw_ld = loudness(audio, sr, offset_sec, len(op), fps)
    loud = raw_ld > np.percentile(raw_ld[s:] if len(raw_ld) > s else raw_ld, 20) + np.log(10 ** 0.6)  # 배경보다 6dB 이상
    lo, hi = lag_range if lag_range else (-max_lag, max_lag)
    best, best_lag = -1.0, 0
    for lag in range(lo, hi + 1):
        i = np.arange(max(s, -lag), min(len(op), len(op) - lag))
        i = i[valid[i]]
        if active_only:
            act = np.convolve(loud.astype(float), np.ones(7), "same") > 0  # 소리 난 곳 ±3프레임
            i = i[act[i + lag]]
        if len(i) < 10:
            continue
        x, y = op[i], ld[i + lag]
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best:
            best, best_lag = r, lag
    return best, best_lag
