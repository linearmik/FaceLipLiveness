from __future__ import annotations

import random
import time

import pytest

from src.challenge import (
    ChallengeExpiredError,
    ChallengeNotFoundError,
    ChallengeReusedError,
    ChallengeStore,
    consume,
    generate,
    pick_digits,
    pick_words,
)
from src.challenge.viseme import closest_pairs, select_words, syllables, viseme_distance, visemes
from src.challenge.vocab import load_distractors, load_hard_distractors, load_vocab, num_classes
from src.common.config import load_config


def _vocab_with_pairs(tmp_path, pairs):
    p = tmp_path / "vocab.yaml"
    words, _ = load_vocab()
    lines = ["words:"] + [f"  {k}: {v}" for k, v in words.items()]
    lines += ["confusing_pairs:"] + [f"  - [{a}, {b}]" for a, b in pairs]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_vocab_has_eight_words_and_matches_lipreading_classes():
    words, _ = load_vocab()
    assert sorted(words) == list(range(8))
    assert num_classes() == 9 == load_config("lipreading")["num_classes"]
    assert not set(load_distractors()) & set(words.values()), "그 외 단어에 챌린지 단어가 있으면 안 됨"


def test_hard_distractors_only_from_distractors(tmp_path):
    # 더 많이 녹화할 "그 외" 단어는 distractors 안의 단어만 (오타나 챌린지 단어는 걸러진다)
    assert load_hard_distractors() and set(load_hard_distractors()) <= set(load_distractors())
    p = tmp_path / "vocab.yaml"
    p.write_text("words: {0: 자동차}\ndistractors: [우유, 눈썹]\nhard_distractors: [우유, 자동차, 없는말]\n",
                 encoding="utf-8")
    assert load_hard_distractors(p) == ["우유"]


def test_vocab_words_are_visually_distinct():
    # 단어를 바꿀 때 입 모양이 너무 비슷한 쌍이 생기지 않게 (scripts/select_vocab.py 로 확인)
    words = list(load_vocab()[0].values())
    assert closest_pairs(words, 1)[0][0] >= 3.0
    assert all(2 <= syllables(w) <= 3 for w in words)


def test_generate_basic_fields():
    c = generate(n_words=3)
    assert len(c.words) == 3
    assert all(0 <= w <= 7 for w in c.words)
    assert c.slot_sec > 0
    assert c.expires_at > c.created_at
    # challenge_id 는 uuid4 형태여야 한다
    assert len(c.challenge_id) == 36 and c.challenge_id.count("-") == 4


def test_generate_text_matches_words():
    words, _ = load_vocab()
    c = generate(n_words=4)
    assert c.text == " ".join(words[w] for w in c.words)


def test_generate_avoids_consecutive_and_confusing_pairs(tmp_path):
    store = ChallengeStore(_vocab_with_pairs(tmp_path, [(0, 3), (1, 4)]))
    rng = random.Random(0)
    for _ in range(300):
        c = store.generate(n_words=4, rng=rng)
        for a, b in zip(c.words, c.words[1:]):
            assert a != b, "같은 단어가 연속으로 나오면 안 됨"
        assert not ({0, 3} <= set(c.words)), "혼동쌍(0, 3)이 한 챌린지에 같이 들어가면 안 됨"
        assert not ({1, 4} <= set(c.words))


def test_consume_returns_same_challenge_once():
    c = generate(n_words=3)
    got = consume(c.challenge_id)
    assert got.challenge_id == c.challenge_id
    assert got.words == c.words


def test_consume_twice_raises_reused():
    c = generate(n_words=3)
    consume(c.challenge_id)
    with pytest.raises(ChallengeReusedError):
        consume(c.challenge_id)


def test_consume_unknown_id_raises_not_found():
    with pytest.raises(ChallengeNotFoundError):
        consume("does-not-exist")


def test_pick_words_avoids_consecutive_and_confusing_pairs(tmp_path):
    # record_session.py 가 쓰는 저수준 API: Challenge 상태 없이 단어 번호만 뽑는다
    path = _vocab_with_pairs(tmp_path, [(2, 5)])
    rng = random.Random(1)
    for _ in range(300):
        ws = pick_words(4, rng=rng, vocab_path=path)
        assert len(ws) == 4 and all(0 <= w <= 7 for w in ws)
        for a, b in zip(ws, ws[1:]):
            assert a != b
        assert not ({2, 5} <= set(ws))


def test_pick_digits_keeps_old_digit_rules():
    # GRID 숫자 개인화 평가용 예전 규칙: 0~9, 일/이/칠·육/구 분리
    rng = random.Random(1)
    for _ in range(300):
        ds = pick_digits(4, rng=rng)
        assert len(ds) == 4 and all(0 <= d <= 9 for d in ds)
        for a, b in zip(ds, ds[1:]):
            assert a != b
        assert len({1, 2, 7} & set(ds)) <= 1
        assert not ({6, 9} <= set(ds))


def test_consume_after_expiry_then_reused():
    store = ChallengeStore()
    c = store.generate(n_words=3, ttl_sec=0.01)
    time.sleep(0.02)
    with pytest.raises(ChallengeExpiredError):
        store.consume(c.challenge_id)
    with pytest.raises(ChallengeReusedError):
        store.consume(c.challenge_id)


def test_visemes_drop_invisible_consonants():
    assert visemes("바나나") == ["P", "A", "T", "A", "T", "A"]
    assert visemes("우유") == ["U", "I", "U"]      # ㅇ 은 입술로 안 보임, ㅠ = I + U
    assert visemes("강") == ["A"]                  # ㄱ, 받침 ㅇ 도 안 보임
    assert syllables("피아노") == 3


def test_viseme_distance_symmetric_and_zero_for_same_shape():
    assert viseme_distance("가", "하") == 0        # 입술로는 같은 모양
    assert viseme_distance("두부", "피아노") == viseme_distance("피아노", "두부") > 0
    assert viseme_distance("포", "푸") == 0.5      # 둥근 모음끼리는 반만


def test_select_words_maximizes_min_distance():
    cands = ["바다", "파도", "마다", "우유", "시소", "토끼"]
    picked = select_words(cands, 3)
    assert len(set(picked)) == 3
    # 입 모양이 같은 바다/마다는 함께 뽑히지 않는다
    assert not {"바다", "마다"} <= set(picked)
