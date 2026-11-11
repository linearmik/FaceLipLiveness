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
)
from src.challenge.vocab import load_vocab


def test_generate_basic_fields():
    c = generate(n_digits=3)
    assert len(c.digits) == 3
    assert all(0 <= d <= 9 for d in c.digits)
    assert c.slot_sec > 0
    assert c.expires_at > c.created_at
    # challenge_id 는 uuid4 형태여야 한다
    assert len(c.challenge_id) == 36 and c.challenge_id.count("-") == 4


def test_generate_text_matches_digits():
    korean_digits, _ = load_vocab()
    c = generate(n_digits=4)
    assert c.text == " ".join(korean_digits[d] for d in c.digits)


def test_generate_avoids_consecutive_and_confusing_pairs():
    store = ChallengeStore()
    rng = random.Random(0)
    for _ in range(300):
        c = store.generate(n_digits=4, rng=rng)
        for a, b in zip(c.digits, c.digits[1:]):
            assert a != b, "같은 숫자가 연속으로 나오면 안 됨"
        # 혼동 그룹 (일/이/칠), (육/구) 는 그룹 안에서 두 개 이상 같이 나오면 안 됨
        assert len({1, 2, 7} & set(c.digits)) <= 1, "일/이/칠 중 두 개 이상이 같이 들어가면 안 됨"
        assert not ({6, 9} <= set(c.digits)), "혼동쌍(6, 9)이 한 챌린지에 같이 들어가면 안 됨"


def test_consume_returns_same_challenge_once():
    c = generate(n_digits=3)
    got = consume(c.challenge_id)
    assert got.challenge_id == c.challenge_id
    assert got.digits == c.digits


def test_consume_twice_raises_reused():
    c = generate(n_digits=3)
    consume(c.challenge_id)
    with pytest.raises(ChallengeReusedError):
        consume(c.challenge_id)


def test_consume_unknown_id_raises_not_found():
    with pytest.raises(ChallengeNotFoundError):
        consume("does-not-exist")


def test_pick_digits_avoids_consecutive_and_confusing_pairs():
    # record_session.py 가 쓰는 저수준 API: Challenge 상태 없이 숫자만 뽑는다
    rng = random.Random(1)
    for _ in range(300):
        ds = pick_digits(4, rng=rng)
        assert len(ds) == 4
        for a, b in zip(ds, ds[1:]):
            assert a != b
        assert len({1, 2, 7} & set(ds)) <= 1
        assert not ({6, 9} <= set(ds))


def test_consume_after_expiry_then_reused():
    store = ChallengeStore()
    c = store.generate(n_digits=3, ttl_sec=0.01)
    time.sleep(0.02)
    with pytest.raises(ChallengeExpiredError):
        store.consume(c.challenge_id)
    with pytest.raises(ChallengeReusedError):
        store.consume(c.challenge_id)
