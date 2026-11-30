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


def sync_score(lip_lm: np.ndarray, valid: np.ndarray, fps: float, audio: np.ndarray, sr: int, offset_sec: float,
               start_sec: float = 0.0, max_lag: int = 5) -> tuple[float, int]:
    # 반환: (최대 상관계수, 그때의 어긋남 프레임 수). 입과 소리는 몇 프레임 어긋날 수 있어 ±max_lag 안에서 가장 높은 값
    op = mouth_opening(lip_lm)
    ld = loudness(audio, sr, offset_sec, len(op), fps)
    s = int(start_sec * fps)
    best, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        i = np.arange(max(s, -lag), min(len(op), len(op) - lag))
        i = i[valid[i]]
        if len(i) < 10:
            continue
        x, y = op[i], ld[i + lag]
        if x.std() < 1e-9 or y.std() < 1e-9:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        if r > best:
            best, best_lag = r, lag
    return best, best_lag
