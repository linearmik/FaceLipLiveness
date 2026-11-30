# 최종 판정 임시 버전 (docs/interface.md 8장 규칙), 황유림 src/fusion 완성 시 교체
from __future__ import annotations

from src.common.types import Decision, FaceScore, LipReadResult, PersonalScore


def decide(face: FaceScore | None, lip: LipReadResult | None, personal: PersonalScore | None,
           thr, valid_ratio: float = 1.0, challenge_error: str | None = None,
           sync: float | None = None, require_sync: bool = False) -> Decision:
    reasons: list[str] = []
    if valid_ratio < thr.valid_ratio_min:
        reasons.append("FACE_TRACKING_LOST")
    if face is None or face.similarity < thr.face_thr:
        reasons.append("FACE_MISMATCH")
    elif face.min_similarity < thr.face_min_thr:
        reasons.append("FACE_SWITCHED")
    if challenge_error:
        reasons.append(challenge_error)
    if lip is not None and lip.challenge_score < thr.challenge_thr:
        reasons.append("CHALLENGE_MISMATCH")
    if require_sync and (sync is None or sync < thr.sync_thr):
        reasons.append("AV_SYNC_FAIL")  # 입과 소리가 같이 움직이지 않음 (녹음 재생, 다른 사람 목소리 등)
    if personal is None or personal.score < thr.personal_thr:
        reasons.append("PERSONAL_MISMATCH")

    scores = {"face": face.similarity if face else None, "face_min": face.min_similarity if face else None,
              "challenge": lip.challenge_score if lip else None, "personal": personal.score if personal else None,
              "personal_method": personal.method if personal else None, "sync": sync,
              "skipped": [] if lip else ["lipreading"]}
    w = thr.fusion_weights
    parts = [(w[k], scores[k]) for k in ("face", "challenge", "personal") if scores[k] is not None]
    fused = sum(a * b for a, b in parts) / sum(a for a, _ in parts) if parts else None  # 없는 점수는 빼고 가중치 재분배
    return Decision(accepted=not reasons, reasons=reasons, scores=scores, fused_score=fused)
