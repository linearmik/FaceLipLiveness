# 챌린지 단어 고르기용: 한글 -> 입 모양(비즘) 순서, 단어 사이 입 모양 거리
# 입술로 보이는 것만 남긴다: ㄱ/ㅋ/ㅎ/ㅇ 는 혀 뒤쪽·목에서 나서 입술로 거의 구별되지 않으므로 지운다
# 거리 = 비즘 순서의 편집 거리 (모음끼리 비슷한 모양은 0.5). 클수록 립리딩으로 구별하기 쉽다
from __future__ import annotations

import itertools

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ",
         "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

# 자음: P 입술 닫힘(ㅁㅂㅃㅍ), T 혀끝(ㄴㄷㄸㄹㅌ), S 이 사이(ㅅㅆㅈㅉㅊ), "" 입술로 안 보임
_CONS = {**dict.fromkeys("ㅁㅂㅃㅍ", "P"), **dict.fromkeys("ㄴㄷㄸㄹㅌ", "T"),
         **dict.fromkeys("ㅅㅆㅈㅉㅊ", "S"), **dict.fromkeys("ㄱㄲㅋㅎㅇ", "")}
# 모음: A 크게 벌림, E 중간 벌림(ㅓㅐㅔ), O 둥글게 벌림, U 둥글게 오므림, I 옆으로 벌림(ㅣㅡ). 이중모음은 두 모양
_VOWEL = {"ㅏ": "A", "ㅐ": "E", "ㅑ": "IA", "ㅒ": "IE", "ㅓ": "E", "ㅔ": "E", "ㅕ": "IE", "ㅖ": "IE",
          "ㅗ": "O", "ㅘ": "OA", "ㅙ": "OE", "ㅚ": "OE", "ㅛ": "IO", "ㅜ": "U", "ㅝ": "UE", "ㅞ": "UE",
          "ㅟ": "UI", "ㅠ": "IU", "ㅡ": "I", "ㅢ": "I", "ㅣ": "I"}
# 받침은 대표음으로 (겹받침은 앞 글자)
_JONG_REP = {"ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ",
             "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ"}
_NEAR = {frozenset("OU"), frozenset("AE"), frozenset("EI")}


def syllables(word: str) -> int:
    # 한글 음절 수 (MAR 폴백이 기대하는 입 열림 횟수의 기준)
    return sum(0xAC00 <= ord(ch) <= 0xD7A3 for ch in word)


def visemes(word: str) -> list[str]:
    out: list[str] = []
    for ch in word:
        code = ord(ch) - 0xAC00
        if not 0 <= code < 11172:
            continue
        cho, jung, jong = code // 588, (code % 588) // 28, code % 28
        out += [v for v in (_CONS[_CHO[cho]], *_VOWEL[_JUNG[jung]]) if v]
        if jong:
            j = _JONG[jong]
            v = _CONS.get(_JONG_REP.get(j, j), "")
            if v:
                out.append(v)
    return out


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return 0.5 if frozenset((a, b)) in _NEAR else 1.0


def viseme_distance(a: str, b: str) -> float:
    x, y = visemes(a), visemes(b)
    prev = [float(j) for j in range(len(y) + 1)]
    for i in range(1, len(x) + 1):
        cur = [float(i)] + [0.0] * len(y)
        for j in range(1, len(y) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + _sub_cost(x[i - 1], y[j - 1]))
        prev = cur
    return prev[-1]


def closest_pairs(words: list[str], k: int = 5) -> list[tuple[float, str, str]]:
    # 입 모양이 가장 가까운 쌍 k 개 (거리, 단어, 단어)
    return sorted((viseme_distance(a, b), a, b) for a, b in itertools.combinations(words, 2))[:k]


def select_words(candidates: list[str], n: int, seed_word: str | None = None) -> list[str]:
    # 가장 가까운 쌍의 거리가 최대가 되도록 n 개를 고른다: 탐욕 선택 후 한 개씩 바꿔 보며 개선
    def score(ws: list[str]) -> tuple[float, float]:
        d = [viseme_distance(a, b) for a, b in itertools.combinations(ws, 2)]
        return (min(d), sum(d) / len(d)) if d else (0.0, 0.0)

    chosen = [seed_word] if seed_word else [candidates[0]]
    while len(chosen) < n:
        rest = [c for c in candidates if c not in chosen]
        chosen.append(max(rest, key=lambda c: (min(viseme_distance(c, w) for w in chosen), c)))
    improved = True
    while improved:
        improved = False
        for i, c in itertools.product(range(n), candidates):
            if c in chosen:
                continue
            trial = chosen[:i] + [c] + chosen[i + 1:]
            if score(trial) > score(chosen):
                chosen, improved = trial, True
    return chosen
