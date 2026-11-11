# 챌린지 숫자 표기, 혼동 쌍 로딩 (configs/challenge_vocab.yaml)
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_PATH = ROOT / "configs" / "challenge_vocab.yaml"

# configs/challenge_vocab.yaml 이 없을 때 쓰는 기본값
_DEFAULT_KOREAN_DIGITS = {
    0: "공", 1: "일", 2: "이", 3: "삼", 4: "사",
    5: "오", 6: "육", 7: "칠", 8: "팔", 9: "구",
}
_DEFAULT_CONFUSING_PAIRS = [(1, 2), (1, 7), (2, 7), (6, 9)]


def load_vocab(path: str | Path = DEFAULT_VOCAB_PATH
               ) -> tuple[dict[int, str], list[tuple[int, int]]]:
    path = Path(path)
    if not path.exists():
        return dict(_DEFAULT_KOREAN_DIGITS), list(_DEFAULT_CONFUSING_PAIRS)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    digits_raw = data.get("korean_digits") or _DEFAULT_KOREAN_DIGITS
    digits = {int(k): v for k, v in digits_raw.items()}
    pairs_raw = data.get("confusing_pairs") or _DEFAULT_CONFUSING_PAIRS
    pairs = [tuple(p) for p in pairs_raw]
    return digits, pairs


def confusion_map(pairs: list[tuple[int, int]]) -> dict[int, set[int]]:
    m: dict[int, set[int]] = {}
    for a, b in pairs:
        m.setdefault(a, set()).add(b)
        m.setdefault(b, set()).add(a)
    return m
