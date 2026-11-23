# 입술 개인화 앙상블: DTW 점수와 샴 점수를 같은 눈금으로 맞춘 뒤 가중 평균 (src/fusion 의 얼굴/챌린지/개인화 융합과는 별개)
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.common.types import PersonalScore, Utterance

METHODS = ("dtw", "siamese")


def calibrate(rows: list[dict]) -> dict:
    # 숫자 단위 점수 행들에서 타인 평균, 본인 평균 -> 이 두 값이 0, 1 이 되게 맞춤
    g = [r["score"] for r in rows if r["kind"] == "genuine"]
    i = [r["score"] for r in rows if r["kind"] == "impostor"]
    if not g or not i:
        raise ValueError("보정에는 본인, 타인 점수가 모두 필요합니다.")
    return {"imp": float(np.mean(i)), "gen": float(np.mean(g))}


def combine(s_dtw: float, s_siam: float, calib: dict, weight: float = 0.5) -> float:
    n = [(s - calib[m]["imp"]) / max(calib[m]["gen"] - calib[m]["imp"], 1e-9)
         for m, s in zip(METHODS, (s_dtw, s_siam))]
    f = weight * n[0] + (1 - weight) * n[1]
    return float(1.0 / (1.0 + np.exp(-6.0 * (f - 0.5))))  # 타인 평균 0.05, 중간 0.5, 본인 평균 0.95


def fuse_rows(dtw_rows: list[dict], siam_rows: list[dict], calib: dict, weight: float = 0.5) -> list[dict]:
    # 같은 시드로 채점한 두 방법의 행은 순서가 같음 (같은 발화끼리 짝)
    keys = ("owner", "digit", "kind", "speaker")
    if len(dtw_rows) != len(siam_rows):
        raise ValueError("두 방법의 행 수가 다릅니다. 같은 시드로 채점해야 합니다.")
    out = []
    for a, b in zip(dtw_rows, siam_rows):
        if any(a[k] != b[k] for k in keys):
            raise ValueError("두 방법의 행 순서가 다릅니다. 같은 시드로 채점해야 합니다.")
        out.append({**a, "score": combine(a["score"], b["score"], calib, weight), "method": "ensemble"})
    return out


def save_calib(path: str | Path, calib: dict, weight: float = 0.5) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**calib, "weight": weight}, indent=2))


def load_calib(path: str | Path) -> tuple[dict, float]:
    c = json.loads(Path(path).read_text())
    return {m: c[m] for m in METHODS}, float(c.get("weight", 0.5))


class EnsemblePersonalizer:
    method = "ensemble"

    def __init__(self, dtw, siamese, calib: dict, weight: float = 0.5, threshold: float = 0.5):
        self.dtw, self.siamese = dtw, siamese
        self.calib, self.weight, self.threshold = calib, weight, threshold

    def enroll(self, user_id: str, utts: list[Utterance]) -> None:
        self.dtw.enroll(user_id, utts)
        self.siamese.enroll(user_id, utts)

    def score(self, user_id: str, utt: Utterance) -> PersonalScore:
        a, b = self.dtw.score(user_id, utt), self.siamese.score(user_id, utt)
        s = combine(a.score, b.score, self.calib, self.weight)
        return PersonalScore(user_id=user_id, distance=1.0 - s, score=s,
                             passed=s >= self.threshold, method=self.method)
