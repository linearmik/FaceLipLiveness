# 개인화 모델 공통 인터페이스, DTW(v1)와 샴 네트워크(v2)가 같은 형태를 따르면 평가 코드를 공유한다
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.common.types import PersonalScore, Utterance


class Personalizer(Protocol):
    method: str

    def enroll(self, user_id: str, utts: list[Utterance]) -> None: ...

    def score(self, user_id: str, utt: Utterance) -> PersonalScore: ...

    def save(self, path: str | Path) -> None: ...
