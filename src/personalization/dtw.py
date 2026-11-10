# 입술 개인화 v1: 고정 문장 입술 좌표 시퀀스를 DTW 거리로 등록 템플릿과 비교
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from src.common.types import PersonalScore, Utterance


def owner_of(utt: Utterance) -> str:
    # fixed 발화의 문장 주인 (본인 발화면 speaker_id, 모방이면 label)
    return utt.speaker_id if utt.label == "fixed" else utt.label


def is_genuine(utt: Utterance) -> bool:
    return owner_of(utt) == utt.speaker_id


def features(utt: Utterance) -> np.ndarray:
    seq = utt.lip_lm.reshape(utt.num_frames, -1).astype(np.float64)
    onsets = utt.meta.get("prompt_onsets_sec")
    start = min(int(onsets[0] * utt.fps), len(seq) - 1) if onsets else 0  # 문장이 뜨기 전 준비 구간 제외
    seq, valid = seq[start:], utt.valid[start:]
    return seq[valid] if valid.any() else seq


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.3) -> float:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    w = max(int(band * max(n, m)), abs(n - m) + 1)  # Sakoe-Chiba 밴드
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - w), min(m, i + w)
        for j in range(j0, j1 + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return float(D[n, m] / (n + m))  # 길이로 정규화


class DTWPersonalizer:
    method = "dtw"

    def __init__(self, threshold: float = 0.5, band: float = 0.3):
        self.threshold = threshold
        self.band = band
        self.templates: dict[str, list[np.ndarray]] = {}
        self.ref: dict[str, float] = {}

    def enroll(self, user_id: str, utts: list[Utterance]) -> None:
        feats = [features(u) for u in utts]
        if len(feats) < 2:
            raise ValueError("등록 발화는 2개 이상 필요합니다 (권장 5개).")
        self.templates[user_id] = feats
        # 본인 등록 발화끼리의 거리 중앙값 = 이 사람의 평소 흔들림
        self.ref[user_id] = float(np.median(
            [dtw_distance(x, y, self.band) for x, y in combinations(feats, 2)]
        ))

    def score(self, user_id: str, utt: Utterance) -> PersonalScore:
        if user_id not in self.templates:
            raise KeyError(f"등록되지 않은 사용자: {user_id}")
        f = features(utt)
        d = min(dtw_distance(f, t, self.band) for t in self.templates[user_id])
        ref = max(self.ref[user_id], 1e-9)
        s = float(np.clip(2 * ref / (ref + d), 0.0, 1.0))  # 평소 흔들림 수준이면 1, 멀어질수록 0
        return PersonalScore(user_id=user_id, distance=d, score=s,
                             passed=s >= self.threshold, method=self.method)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"{u}__{i}": t for u, ts in self.templates.items() for i, t in enumerate(ts)}
        np.savez_compressed(path, **arrays, _ref=json.dumps(self.ref),
                            _cfg=json.dumps({"threshold": self.threshold, "band": self.band}))

    @classmethod
    def load(cls, path: str | Path) -> "DTWPersonalizer":
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(str(z["_cfg"]))
            obj = cls(**cfg)
            obj.ref = json.loads(str(z["_ref"]))
            for key in sorted(k for k in z.files if not k.startswith("_")):
                user, _ = key.rsplit("__", 1)
                obj.templates.setdefault(user, []).append(z[key])
        return obj
