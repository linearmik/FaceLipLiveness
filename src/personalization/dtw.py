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


_INNER_TOP, _INNER_BOTTOM = 1, 2  # LIP_IDX 안에서 13(윗입술 안쪽), 14(아랫입술 안쪽)의 위치


def speaking_span(lip_lm: np.ndarray, margin: int = 3, ratio: float = 0.3) -> tuple[int, int]:
    # 입 벌림이 (최소 + ratio * 범위)를 넘는 첫 프레임 ~ 마지막 프레임, 앞뒤 margin 여유
    opening = lip_lm[:, _INNER_BOTTOM, 1] - lip_lm[:, _INNER_TOP, 1]
    lo, hi = float(opening.min()), float(opening.max())
    active = np.where(opening > lo + ratio * (hi - lo))[0]
    if hi - lo < 1e-6 or len(active) == 0:
        return 0, len(lip_lm)
    return max(0, int(active[0]) - margin), min(len(lip_lm), int(active[-1]) + margin + 1)


def features(utt: Utterance) -> np.ndarray:
    seq = utt.lip_lm.reshape(utt.num_frames, -1).astype(np.float64)
    lm, valid = utt.lip_lm, utt.valid
    onsets = utt.meta.get("prompt_onsets_sec")
    if onsets:  # 녹화 도구 영상: 숫자가 뜨기 전은 버리고, 입이 움직인 구간만 (GRID 는 이미 단어 구간이라 해당 없음)
        start = min(int(onsets[0] * utt.fps), len(seq) - 1)
        seq, lm, valid = seq[start:], lm[start:], valid[start:]
        a, b = speaking_span(lm)
        seq, valid = seq[a:b], valid[a:b]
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


FEATS = ("pos", "posvel")


class DTWPersonalizer:
    method = "dtw"

    def __init__(self, threshold: float = 0.5, band: float = 0.3, feat: str = "pos",
                 mu: np.ndarray | None = None, sd: np.ndarray | None = None):
        if feat not in FEATS:
            raise ValueError(f"feat 은 {FEATS} 중 하나: {feat}")
        if feat == "posvel" and (mu is None or sd is None):
            raise ValueError("feat='posvel' 은 표준화용 mu, sd 가 필요합니다 (샴 체크포인트의 값).")
        self.threshold = threshold
        self.band = band
        self.feat = feat
        self.mu = None if mu is None else np.asarray(mu, np.float64)
        self.sd = None if sd is None else np.asarray(sd, np.float64)
        self.templates: dict[str, list[np.ndarray]] = {}
        self.ref: dict[str, float] = {}
        self.n_base: dict[str, int] = {}

    def _features(self, utt: Utterance) -> np.ndarray:
        x = features(utt)
        if self.feat == "pos":
            return x
        # 좌표 + 변화량을 학습 데이터 기준으로 표준화 (변화량 값이 작아 그냥 붙이면 거의 무시됨)
        x = np.concatenate([x, np.diff(x, axis=0, prepend=x[:1])], axis=1)
        return (x - self.mu) / self.sd

    def _update_ref(self, user_id: str) -> None:
        # 본인 등록 발화끼리의 거리 중앙값 = 이 사람의 평소 흔들림
        self.ref[user_id] = float(np.median(
            [dtw_distance(x, y, self.band) for x, y in combinations(self.templates[user_id], 2)]
        ))

    def enroll(self, user_id: str, utts: list[Utterance]) -> None:
        feats = [self._features(u) for u in utts]
        if len(feats) < 2:
            raise ValueError("등록 발화는 2개 이상 필요합니다 (권장 5개).")
        self.templates[user_id] = feats
        self.n_base[user_id] = len(feats)
        self._update_ref(user_id)

    def add_templates(self, user_id: str, utts: list[Utterance], max_templates: int = 10) -> None:
        # 템플릿 갱신: 처음 등록한 것은 남기고, 추가분은 오래된 것부터 교체
        ts, base = self.templates[user_id], self.n_base.get(user_id, len(self.templates[user_id]))
        ts += [self._features(u) for u in utts]
        while len(ts) > max(max_templates, base):
            ts.pop(base)
        self._update_ref(user_id)

    def score(self, user_id: str, utt: Utterance) -> PersonalScore:
        if user_id not in self.templates:
            raise KeyError(f"등록되지 않은 사용자: {user_id}")
        f = self._features(utt)
        d = min(dtw_distance(f, t, self.band) for t in self.templates[user_id])
        ref = max(self.ref[user_id], 1e-9)
        s = float(ref / (ref + d))  # 템플릿과 같으면 1, 평소 흔들림만큼 멀면 0.5, 멀어질수록 0
        return PersonalScore(user_id=user_id, distance=d, score=s,
                             passed=s >= self.threshold, method=self.method)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"{u}__{i:03d}": t for u, ts in self.templates.items() for i, t in enumerate(ts)}
        if self.feat == "posvel":
            arrays.update(_mu=self.mu, _sd=self.sd)
        np.savez_compressed(path, **arrays, _ref=json.dumps(self.ref), _base=json.dumps(self.n_base),
                            _cfg=json.dumps({"threshold": self.threshold, "band": self.band, "feat": self.feat}))

    def load_templates(self, path: str | Path) -> None:
        loaded = type(self).load(path)
        self.templates.update(loaded.templates)
        self.ref.update(loaded.ref)
        self.n_base.update(loaded.n_base)

    @classmethod
    def load(cls, path: str | Path) -> "DTWPersonalizer":
        with np.load(path, allow_pickle=False) as z:
            cfg = json.loads(str(z["_cfg"]))
            if "_mu" in z.files:
                cfg.update(mu=z["_mu"], sd=z["_sd"])
            obj = cls(**cfg)
            obj.ref = json.loads(str(z["_ref"]))
            for key in sorted(k for k in z.files if not k.startswith("_")):
                user, _ = key.rsplit("__", 1)
                obj.templates.setdefault(user, []).append(z[key])
            base = json.loads(str(z["_base"])) if "_base" in z.files else {}
            obj.n_base = {u: base.get(u, len(ts)) for u, ts in obj.templates.items()}
        return obj
