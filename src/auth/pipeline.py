# 인증 전체 흐름: 얼굴 인식 -> 챌린지 확인 -> 숫자별 입술 개인화 -> 립리딩(있으면) -> 판정 -> 템플릿 갱신 -> 감사로그
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.auth.audit import log_decision
from src.auth.decide import decide
from src.auth.segment import split_challenge
from src.challenge import (Challenge, ChallengeExpiredError, ChallengeNotFoundError, ChallengeReusedError,
                           ChallengeStore)
from src.common.config import ROOT, load_config, load_thresholds
from src.common.types import Decision, FrameResult, PersonalScore, Utterance
from src.personalization import load_default_personalizer
from src.preprocess import select_quality_frames

CHALLENGE_ERRORS = {ChallengeExpiredError: "CHALLENGE_EXPIRED", ChallengeReusedError: "CHALLENGE_REUSED",
                    ChallengeNotFoundError: "CHALLENGE_NOT_FOUND"}


def consume_challenge(store: ChallengeStore, challenge_id: str) -> tuple[Challenge | None, str | None]:
    try:
        return store.consume(challenge_id), None
    except tuple(CHALLENGE_ERRORS) as e:
        return getattr(e, "challenge", None), CHALLENGE_ERRORS[type(e)]


def face_samples(frames: list[FrameResult], face_cfg: dict, fps: float = 25.0) -> list[np.ndarray]:
    # 품질 상위 프레임 + 1초에 1장 (발화 도중 사람이 바뀌는지 min_similarity 로 확인)
    best = select_quality_frames(frames, face_cfg.get("quality_frames", 5), face_cfg.get("max_abs_yaw", 20.0),
                                 face_cfg.get("min_sharpness", 20.0))
    step = max(1, int(round(fps)))
    per_sec = [r for r in frames[::step] if r.face_found and r.aligned_face is not None]
    seen, out = set(), []
    for r in best + per_sec:
        if id(r) not in seen:
            seen.add(id(r))
            out.append(r.aligned_face)
    return out


class Authenticator:
    def __init__(self, personalizer=None, templates_path: str | Path = ROOT / "data/enrolled/lip.npz",
                 audit_path: str | Path = ROOT / "data/enrolled/audit.sqlite",
                 delay_sec: float | None = None, tail_sec: float | None = None):
        cfg = load_config("personalization")
        self.thr = load_thresholds()
        self.face_cfg = load_config("face")
        self.update_cfg = cfg.get("update", {})
        self.lip = personalizer or load_default_personalizer()
        self.templates_path = Path(templates_path)
        self.audit_path = Path(audit_path)
        seg = cfg.get("segment", {})
        self.delay_sec = seg.get("delay_sec", 0.4) if delay_sec is None else delay_sec
        self.tail_sec = seg.get("tail_sec", 1.0) if tail_sec is None else tail_sec
        try:
            self.lip.load_templates(self.templates_path)
        except FileNotFoundError:
            pass

    def enroll(self, user_id: str, digit_utts: dict[int, list[Utterance]], faces: list[np.ndarray]) -> None:
        from src import face
        if faces:
            face.enroll(user_id, faces)
        for d, utts in sorted(digit_utts.items()):
            self.lip.enroll(f"{user_id}:{d}", utts)
        self.lip.save(self.templates_path)

    def personal_score(self, user_id: str, segments: list[Utterance]) -> tuple[PersonalScore, list[PersonalScore]]:
        per = [self.lip.score(f"{user_id}:{s.label}", s) for s in segments]
        s = float(np.mean([p.score for p in per]))
        return PersonalScore(user_id=user_id, distance=float(np.mean([p.distance for p in per])), score=s,
                             passed=s >= self.thr.personal_thr, method=self.lip.method), per

    def _maybe_update(self, user_id: str, d: Decision, segments: list[Utterance]) -> bool:
        u = self.update_cfg
        if not (d.accepted and u.get("enabled", False) and hasattr(self.lip, "add_templates")):
            return False
        if d.scores["face"] < self.thr.face_thr + u.get("face_margin", 0.1):
            return False
        if d.scores["personal"] < self.thr.personal_thr + u.get("personal_margin", 0.1):
            return False
        try:
            for s in segments:
                self.lip.add_templates(f"{user_id}:{s.label}", [s], u.get("max_templates", 10))
        except ValueError:
            return False
        self.lip.save(self.templates_path)
        return True

    def authenticate(self, user_id: str, utt: Utterance, frames: list[FrameResult], challenge: Challenge,
                     onsets: list[float], durations: list[float], challenge_error: str | None = None,
                     update: bool = True) -> tuple[Decision, bool]:
        from src import face
        faces = face_samples(frames, self.face_cfg, utt.fps)
        face_score = face.verify(user_id, faces) if faces else None
        segments = split_challenge(utt, challenge.digits, onsets, durations, self.tail_sec, self.delay_sec)
        personal, per = self.personal_score(user_id, segments)
        try:
            from src.lipreading import predict
            lip = predict(utt, challenge, onsets[0])
        except NotImplementedError:
            lip = None  # 립리딩 모델 연결 전
        d = decide(face_score, lip, personal, self.thr, utt.valid_ratio, challenge_error)
        d.scores["personal_per_digit"] = [p.score for p in per]
        updated = update and self._maybe_update(user_id, d, segments)
        log_decision(self.audit_path, user_id, challenge.challenge_id, d, updated)
        return d, updated
