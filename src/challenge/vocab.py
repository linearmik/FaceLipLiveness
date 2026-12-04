# 챌린지 단어 표기, 혼동 쌍, "그 외" 녹화 단어 로딩 (configs/challenge_vocab.yaml)
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCAB_PATH = ROOT / "configs" / "challenge_vocab.yaml"
OTHER_LABEL = "other"   # 녹화 파일 word_other_r<회차>.mp4, 립리딩 마지막 클래스 (챌린지 단어가 아닌 발화)

# configs/challenge_vocab.yaml 이 없을 때 쓰는 기본값
_DEFAULT_WORDS = {0: "자동차", 1: "무지개", 2: "도서관", 3: "지하철", 4: "두부", 5: "연필", 6: "눈사람", 7: "피아노"}
_DEFAULT_DISTRACTORS = ["자전거", "도시락", "지우개", "연극", "눈썹", "피자", "무궁화", "우유", "바나나", "두더지"]

# 예전 숫자 챌린지 (GRID 숫자 데이터로 하는 숫자 단위 개인화 평가, 예전 digit 녹화 읽기용)
KOREAN_DIGITS = {0: "공", 1: "일", 2: "이", 3: "삼", 4: "사", 5: "오", 6: "육", 7: "칠", 8: "팔", 9: "구"}
DIGIT_CONFUSING_PAIRS = [(1, 2), (1, 7), (2, 7), (6, 9)]


def _read(path: str | Path) -> dict:
    path = Path(path)
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def load_vocab(path: str | Path = DEFAULT_VOCAB_PATH) -> tuple[dict[int, str], list[tuple[int, int]]]:
    # (단어 번호 -> 한글, 혼동 쌍)
    data = _read(path)
    words = {int(k): v for k, v in (data.get("words") or _DEFAULT_WORDS).items()}
    pairs = [tuple(p) for p in (data.get("confusing_pairs") or [])]
    return words, pairs


def load_distractors(path: str | Path = DEFAULT_VOCAB_PATH) -> list[str]:
    return list(_read(path).get("distractors") or _DEFAULT_DISTRACTORS)


def load_hard_distractors(path: str | Path = DEFAULT_VOCAB_PATH) -> list[str]:
    # 챌린지 단어로 잘못 통과되는 "그 외" 단어 (녹화 때 더 많이 찍는다). distractors 에 없는 단어는 무시
    allowed = set(load_distractors(path))
    return [t for t in (_read(path).get("hard_distractors") or []) if t in allowed]


def load_roman(path: str | Path = DEFAULT_VOCAB_PATH) -> dict[int, str]:
    # 그림(영어)용 단어 로마자 표기, 없는 단어는 한글 그대로
    words, _ = load_vocab(path)
    roman = {int(k): v for k, v in (_read(path).get("roman") or {}).items()}
    return {k: roman.get(k, w) for k, w in words.items()}


def num_classes(path: str | Path = DEFAULT_VOCAB_PATH) -> int:
    # 립리딩 클래스 수 = 단어 수 + "그 외" 1
    return len(load_vocab(path)[0]) + 1


def confusion_map(pairs: list[tuple[int, int]]) -> dict[int, set[int]]:
    m: dict[int, set[int]] = {}
    for a, b in pairs:
        m.setdefault(a, set()).add(b)
        m.setdefault(b, set()).add(a)
    return m
