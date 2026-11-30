# 챌린지 단어 고르기: 후보 단어 중 입 모양(비즘)이 서로 가장 다른 n 개 (로직은 src/challenge/viseme.py)
# 사용: python scripts/select_vocab.py                    # 기본 후보에서 8개, 지금 configs/challenge_vocab.yaml 과 비교
#       python scripts/select_vocab.py --n 8 --candidates 바나나 우유 피아노 ...
# 고른 결과를 configs/challenge_vocab.yaml 의 words 에 옮기면 된다 (이미 녹화한 단어 번호가 바뀌지 않게 주의)
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge.viseme import closest_pairs, select_words, syllables, visemes  # noqa: E402
from src.challenge.vocab import load_distractors, load_vocab  # noqa: E402

# 누구나 아는 2~3음절 명사. 숫자 음절로만 된 단어(오이 등)는 "그 외"(숫자 녹화)와 헷갈려 뺐다
CANDIDATES = ("바나나 우유 피아노 무지개 토마토 기차 호랑이 비행기 사과 모자 포도 나비 우산 시계 딸기 수박 고구마 "
              "자동차 바다 하늘 구름 사탕 의자 냉장고 지하철 병원 학교 눈사람 바지 양말 장미 코끼리 오리 부엉이 "
              "도서관 아침 미소 버스 연필 물고기 사자 두부 마스크 거북이 가방 우체국 파도 소풍").split()


def show(title: str, words: list[str]) -> None:
    print(f"\n[{title}]")
    for w in words:
        print(f"  {w:<5} {syllables(w)}음절  {' '.join(visemes(w))}")
    print("  가장 가까운 쌍:", ", ".join(f"{a}/{b} {d:.1f}" for d, a, b in closest_pairs(words, 3)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--candidates", nargs="+", default=CANDIDATES)
    ap.add_argument("--min-syllables", type=int, default=2)
    ap.add_argument("--max-syllables", type=int, default=3, help="clip_frames(1.4초) 안에 들어오게")
    args = ap.parse_args()

    cands = [w for w in dict.fromkeys(args.candidates) if args.min_syllables <= syllables(w) <= args.max_syllables]
    if len(cands) < args.n:
        sys.exit(f"조건에 맞는 후보가 {len(cands)}개뿐입니다 (필요 {args.n}개).")
    show("추천", select_words(cands, args.n))
    show("지금 configs/challenge_vocab.yaml", [w for _, w in sorted(load_vocab()[0].items())])
    current = [w for _, w in sorted(load_vocab()[0].items())]
    print("\n[그 외 단어 -> 가장 비슷한 챌린지 단어] (가까울수록 '그 외' 학습에 쓸모 있음)")
    for d in load_distractors():
        dist, _, w = min(closest_pairs([d, c], 1)[0] for c in current)
        print(f"  {d:<5} -> {w} ({dist:.1f})")


if __name__ == "__main__":
    main()
