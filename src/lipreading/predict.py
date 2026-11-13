# ④ 립리딩 추론 진입점 (docs/interface.md 6장)
from __future__ import annotations

from src.common.types import Challenge, LipReadResult, Utterance


def predict(utt: Utterance, challenge: Challenge, t0: float) -> LipReadResult:
    raise NotImplementedError
