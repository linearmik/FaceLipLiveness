# 인증 흐름: 얼굴 -> 챌린지 -> 개인화(목소리) + 입-소리 동기 -> 립리딩 -> 판정 -> 템플릿 갱신 -> 감사로그
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.auth.segment import split_challenge
from src.challenge import (Challenge, ChallengeExpiredError, ChallengeNotFoundError, ChallengeReusedError,
                           ChallengeStore)
from src.common.config import ROOT, load_config, load_thresholds
from src.common.types import Decision, FrameResult, PersonalScore, Utterance
from src.fusion import decide, log_decision
from src.personalization import load_default_personalizer
from src.preprocess import select_quality_frames
from src.voice import SR, align_to_video, crop, speech_frames, sync_score

CHALLENGE_ERRORS = {ChallengeExpiredError: "CHALLENGE_EXPIRED", ChallengeReusedError: "CHALLENGE_REUSED",
                    ChallengeNotFoundError: "CHALLENGE_NOT_FOUND"}


def consume_challenge(store: ChallengeStore, challenge_id: str) -> tuple[Challenge | None, str | None]:
    try:
        return store.consume(challenge_id), None
    except tuple(CHALLENGE_ERRORS) as e:
        return getattr(e, "challenge", None), CHALLENGE_ERRORS[type(e)]


def face_samples(frames: list[FrameResult], face_cfg: dict, fps: float = 25.0) -> list[np.ndarray]:
    # 1초에 1장은 발화 도중 사람이 바뀌는지 보려고 (min_similarity)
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
    def __init__(self, personalizer=None, templates_path: str | Path | None = None,
                 audit_path: str | Path = ROOT / "data/enrolled/audit.sqlite",
                 delay_sec: float | None = None, tail_sec: float | None = None):
        cfg = load_config("personalization")
        self.thr = load_thresholds()
        self.face_cfg = load_config("face")
        self.update_cfg = cfg.get("update", {})
        self.voice_cfg, self.sync_cfg = cfg.get("voice", {}), cfg.get("sync", {})
        self.personal = personalizer or load_default_personalizer()
        self.is_voice = self.personal.method == "voice"
        name = "voice.npz" if self.is_voice else "lip.npz"
        self.templates_path = Path(templates_path) if templates_path else ROOT / "data/enrolled" / name
        self.audit_path = Path(audit_path)
        seg = cfg.get("segment", {})
        self.delay_sec = seg.get("delay_sec", 0.4) if delay_sec is None else delay_sec
        self.tail_sec = seg.get("tail_sec", 1.0) if tail_sec is None else tail_sec
        try:
            self.personal.load_templates(self.templates_path)
        except FileNotFoundError:
            pass

    def warmup(self) -> dict:
        # 실시간 데모: 모델을 시작할 때 한 번에 불러와 첫 인증이 느리지 않게 (모두 lru_cache 라 다음부터는 재사용)
        from src import face
        face.embed([np.zeros((112, 112, 3), np.uint8)])
        status = {"face": "buffalo_l"}
        if self.is_voice:
            self.personal.embed(np.zeros(SR, np.float32), SR)
            status["personal"] = "ecapa"
        if self.is_voice and self.sync_cfg.get("method", "envelope") == "syncnet":
            from src.voice.syncnet import load_model
            load_model()
            status["sync"] = "syncnet"
        status["lipreading"] = self._warmup_lipreading()
        return status

    @staticmethod
    def _warmup_lipreading() -> str:
        # predict() 와 같은 순서로 체크포인트를 찾는다. 하나도 없으면 predict() 는 MAR 규칙으로 대신한다
        from src.lipreading.predict import _default_classifier, checkpoint_candidates
        pc = load_config("lipreading").get("predict", {})
        if pc.get("use_model", True):
            for ckpt in checkpoint_candidates(pc):
                if _default_classifier(ckpt) is not None:
                    return ckpt
        print("[warn] 립리딩 가중치를 찾지 못해 MAR 규칙(입 벌림 비율)으로 대신합니다. "
              f"configs/lipreading.yaml predict.checkpoints 위치를 확인하세요: {checkpoint_candidates(pc)}")
        return "mar"

    def enroll(self, user_id: str, faces: list[np.ndarray], digit_utts: dict[int, list[Utterance]] | None = None,
               audios: list[np.ndarray] | None = None) -> None:
        from src import face
        if faces:
            face.enroll(user_id, faces)
        if self.is_voice:
            self.personal.enroll(user_id, audios or [])
        else:
            for d, utts in sorted((digit_utts or {}).items()):
                self.personal.enroll(f"{user_id}:{d}", utts)
        self.personal.save(self.templates_path)

    def sync(self, utt: Utterance, frames: list[FrameResult], audio: np.ndarray, sr: int, offset: float,
             start_sec: float) -> float:
        c = self.sync_cfg
        if c.get("method", "envelope") == "syncnet":
            from src.voice.syncnet import aud_feats, conf_from_feats, crops_array, lip_feats
            crops = crops_array(frames)
            act = speech_frames(audio, sr, offset, len(crops), utt.fps) if c.get("speech_only") else None
            return conf_from_feats(lip_feats(crops), aud_feats(audio, sr, offset, len(crops)), int(start_sec * utt.fps),
                                   active=act)[0]
        lr = c.get("lag_range")
        return sync_score(utt.lip_lm, utt.valid, utt.fps, audio, sr, offset, start_sec, c.get("max_lag_frames", 5),
                          c.get("mode", "level"), lag_range=tuple(lr) if lr else None)[0]

    def speech_audio(self, audio: np.ndarray, sr: int, offset: float, onsets: list[float]) -> np.ndarray:
        return crop(audio, sr, offset, max(0.0, onsets[0] - self.voice_cfg.get("lead_sec", 0.2)))

    def lip_personal_score(self, user_id: str, segments: list[Utterance]) -> tuple[PersonalScore, list[float]]:
        per = [self.personal.score(f"{user_id}:{s.label}", s) for s in segments]
        s = float(np.mean([p.score for p in per]))
        return PersonalScore(user_id=user_id, distance=float(np.mean([p.distance for p in per])), score=s,
                             passed=s >= self.thr.personal_thr, method=self.personal.method), [p.score for p in per]

    def _maybe_update(self, user_id: str, d: Decision, samples: list, keys: list[str]) -> bool:
        u = self.update_cfg
        if not (d.accepted and u.get("enabled", False) and hasattr(self.personal, "add_templates")):
            return False
        if d.scores["face"] < self.thr.face_thr + u.get("face_margin", 0.1):
            return False
        if d.scores["personal"] < self.thr.personal_thr + u.get("personal_margin", 0.1):
            return False
        cap = u.get("max_templates", 10) * (4 if self.is_voice else 1)
        try:
            for k, x in zip(keys, samples):
                self.personal.add_templates(k, [x], cap)
        except ValueError:
            return False
        self.personal.save(self.templates_path)
        return True

    def authenticate(self, user_id: str, utt: Utterance, frames: list[FrameResult], challenge: Challenge,
                     onsets: list[float], durations: list[float], challenge_error: str | None = None,
                     update: bool = True, audio: np.ndarray | None = None, sr: int = 16000,
                     audio_offset: float = 0.0, actual_user: str | None = None) -> tuple[Decision, bool]:
        # actual_user: 실시간 평가에서 실제로 카메라 앞에 있던 사람 (감사로그에만 남김)
        from src import face
        faces = face_samples(frames, self.face_cfg, utt.fps)
        face_score = face.verify(user_id, faces) if faces else None
        sync, per, samples, keys = None, [], [], []
        if self.is_voice:
            personal = None
            if audio is not None and len(audio):
                speech = self.speech_audio(audio, sr, audio_offset, onsets)
                personal = self.personal.score(user_id, speech)
                start = max(0.0, onsets[0] - self.voice_cfg.get("lead_sec", 0.2))
                sync = self.sync(utt, frames, audio, sr, audio_offset, start)
                samples, keys = [speech], [user_id]
        else:
            segments = split_challenge(utt, challenge.words, onsets, durations, self.tail_sec, self.delay_sec)
            personal, per = self.lip_personal_score(user_id, segments)
            samples, keys = segments, [f"{user_id}:{x.label}" for x in segments]
        try:
            from src.lipreading import predict
            from src.lipreading.audio import AudioTrack
            track = AudioTrack(align_to_video(audio, sr, audio_offset), sr) if audio is not None and len(audio) else None
            lip = predict(utt, challenge, onsets[0], audio=track)
        except NotImplementedError:
            lip = None
        d = decide(face_score, lip, personal, self.thr, utt.valid_ratio, challenge_error,
                   sync if self.is_voice else None, require_sync=self.is_voice)
        if per:
            d.scores["personal_per_digit"] = per
        if lip is not None:  # 단어별 원인 분석용 (감사로그): 챌린지 단어와 그 단어의 확률
            d.scores["challenge_words"] = list(challenge.words)
            d.scores["challenge_word_probs"] = [float(lip.probs[i, w]) for i, w in enumerate(challenge.words)]
        updated =update and personal is not None and self._maybe_update(user_id, d, samples, keys)
        log_decision(self.audit_path, user_id, challenge.challenge_id, d, updated, actual_user=actual_user)
        return d, updated
