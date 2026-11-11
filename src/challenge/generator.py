# ③ 챌린지 생성/소비 (docs/interface.md 5장)
from __future__ import annotations

import random
import threading
import time
import uuid
from pathlib import Path

from src.challenge.vocab import DEFAULT_VOCAB_PATH, confusion_map, load_vocab
from src.common.types import Challenge

DEFAULT_SLOT_SEC = 1.0
DEFAULT_TTL_SEC = 15.0
MAX_TRIES = 200


class ChallengeError(Exception):
    """챌린지 검증 공통 예외."""


class ChallengeNotFoundError(ChallengeError):
    def __init__(self, challenge_id: str):
        super().__init__(f"알 수 없는 challenge_id: {challenge_id}")
        self.challenge_id = challenge_id


class ChallengeReusedError(ChallengeError):
    def __init__(self, challenge_id: str):
        super().__init__(f"이미 사용된 challenge_id (재전송 공격 방지): {challenge_id}")
        self.challenge_id = challenge_id


class ChallengeExpiredError(ChallengeError):
    def __init__(self, challenge: Challenge):
        super().__init__(f"만료된 challenge_id: {challenge.challenge_id}")
        self.challenge = challenge


def _pick_digits(n_digits: int, confuse: dict[int, set[int]], rng: random.Random) -> list[int]:
    # 같은 숫자 연속 금지 + 혼동쌍은 시퀀스 전체에서 함께 등장 금지
    for _ in range(MAX_TRIES):
        seq: list[int] = []
        for _ in range(n_digits):
            candidates = [
                d for d in range(10)
                if (not seq or d != seq[-1])
                and not any(d in confuse.get(s, ()) for s in seq)
            ]
            if not candidates:
                break
            seq.append(rng.choice(candidates))
        if len(seq) == n_digits:
            return seq
    raise RuntimeError(
        "조건(연속 금지, 혼동쌍 분리)을 만족하는 챌린지 시퀀스를 만들지 못했습니다. "
        "n_digits 또는 configs/challenge_vocab.yaml 의 confusing_pairs 를 확인하세요."
    )


class ChallengeStore:
    """생성된 챌린지의 1회성 소비를 관리한다 (재전송 공격 방지)."""

    def __init__(self, vocab_path: str | Path = DEFAULT_VOCAB_PATH):
        self._digits, pairs = load_vocab(vocab_path)
        self._confuse = confusion_map(pairs)
        self._lock = threading.Lock()
        self._active: dict[str, Challenge] = {}
        self._used: set[str] = set()

    def generate(self, n_digits: int = 3, slot_sec: float = DEFAULT_SLOT_SEC,
                 ttl_sec: float = DEFAULT_TTL_SEC,
                 rng: random.Random | None = None) -> Challenge:
        rng = rng or random.Random()
        digits = _pick_digits(n_digits, self._confuse, rng)
        now = time.time()
        challenge = Challenge(
            challenge_id=str(uuid.uuid4()),
            digits=digits,
            text=" ".join(self._digits[d] for d in digits),
            slot_sec=slot_sec,
            created_at=now,
            expires_at=now + ttl_sec,
        )
        with self._lock:
            self._purge_stale(now)
            self._active[challenge.challenge_id] = challenge
        return challenge

    def consume(self, challenge_id: str) -> Challenge:
        with self._lock:
            if challenge_id in self._used:
                raise ChallengeReusedError(challenge_id)
            challenge = self._active.pop(challenge_id, None)
            if challenge is None:
                raise ChallengeNotFoundError(challenge_id)
            self._used.add(challenge_id)
        if time.time() > challenge.expires_at:
            raise ChallengeExpiredError(challenge)
        return challenge

    def _purge_stale(self, now: float, grace_sec: float = 60.0) -> None:
        # 만료된 지 한참 지나 더 이상 재전송 공격 의미가 없는 항목은 메모리에서 정리
        stale = [cid for cid, c in self._active.items() if now > c.expires_at + grace_sec]
        for cid in stale:
            self._active.pop(cid, None)


def pick_digits(n_digits: int = 3, rng: random.Random | None = None,
                vocab_path: str | Path = DEFAULT_VOCAB_PATH) -> list[int]:
    """연속 금지 + 혼동쌍 분리 조건만 적용해 숫자 시퀀스를 뽑는다.

    challenge_id/만료 같은 상태 관리가 필요 없는 곳(녹화 도구 등)에서 재사용한다.
    """
    _, pairs = load_vocab(vocab_path)
    return _pick_digits(n_digits, confusion_map(pairs), rng or random.Random())


_default_store = ChallengeStore()


def generate(n_digits: int = 3, slot_sec: float = DEFAULT_SLOT_SEC,
             ttl_sec: float = DEFAULT_TTL_SEC,
             rng: random.Random | None = None) -> Challenge:
    return _default_store.generate(n_digits, slot_sec, ttl_sec, rng)


def consume(challenge_id: str) -> Challenge:
    return _default_store.consume(challenge_id)
