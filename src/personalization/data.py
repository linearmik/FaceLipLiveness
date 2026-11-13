from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from src.common.types import Utterance
from src.preprocess import load_utterance


def load_digit_utts(data: str | Path, min_valid: float = 0.8) -> dict[str, dict[int, list[Utterance]]]:
    # {화자: {숫자: [발화, ...]}}
    out: dict[str, dict[int, list[Utterance]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(Path(data).rglob("digit_*.npz")):
        u = load_utterance(p)
        if u.is_usable(min_valid) and u.label.isdigit():
            out[u.speaker_id][int(u.label)].append(u)
    return out


def split_speakers(speakers: list[str], test_ratio: float = 0.3, seed: int = 0) -> dict[str, list[str]]:
    # 학습 화자와 평가 화자를 겹치지 않게 나눔
    spk = sorted(speakers)
    random.Random(seed).shuffle(spk)
    n_test = max(1, round(len(spk) * test_ratio))
    return {"train": sorted(spk[n_test:]), "test": sorted(spk[:n_test])}
