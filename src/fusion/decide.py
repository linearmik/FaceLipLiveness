# ⑥ 점수 융합: 판정 순서와 거부 사유 코드 (docs/interface.md 8장)
# 판정은 조건(게이트)으로 하고, fused_score 는 있는 점수만으로 가중치를 다시 나눈 참고값
from __future__ import annotations

from src.common.types import Decision, FaceScore, LipReadResult, PersonalScore

# 판정 순서대로, 결과 화면에는 이 문구를 보여 준다
REASON_TEXT = {
    "FACE_TRACKING_LOST": "얼굴이 화면에서 자주 벗어났습니다",
    "FACE_MISMATCH": "등록된 얼굴과 다릅니다",
    "FACE_SWITCHED": "인증 도중 다른 얼굴이 보였습니다",
    "CHALLENGE_NOT_FOUND": "챌린지를 찾을 수 없습니다",
    "CHALLENGE_EXPIRED": "챌린지 시간이 지났습니다",
    "CHALLENGE_REUSED": "이미 사용한 챌린지입니다",
    "CHALLENGE_MISMATCH": "화면의 단어와 입 모양이 다릅니다",
    "AV_SYNC_FAIL": "입 모양과 목소리가 맞지 않습니다",
    "PERSONAL_MISMATCH": "등록된 목소리와 다릅니다",
}
REASON_ORDER = list(REASON_TEXT)


def reason_text(code: str) -> str:
    return REASON_TEXT.get(code, code)


def face_gate(face: FaceScore | None, thr, valid_ratio: float = 1.0) -> list[str]:
    # 얼굴 단계 판정: 챌린지 전에 얼굴만 보고 바로 거부할 때도 쓴다
    reasons: list[str] = []
    if valid_ratio < thr.valid_ratio_min:
        reasons.append("FACE_TRACKING_LOST")
    if face is None or face.similarity < thr.face_thr:
        reasons.append("FACE_MISMATCH")
    elif face.min_similarity < thr.face_min_thr:
        reasons.append("FACE_SWITCHED")
    return reasons


def fused_score(scores: dict, weights: dict) -> float | None:
    # 입-소리 동기(SyncNet 확신도)는 0~1 범위가 아니라서 넣지 않고 판정 조건으로만 쓴다
    parts = [(weights[k], scores[k]) for k in ("face", "challenge", "personal")
             if k in weights and scores.get(k) is not None]
    total = sum(w for w, _ in parts)
    return sum(w * s for w, s in parts) / total if total else None


def decide(face: FaceScore | None, lip: LipReadResult | None, personal: PersonalScore | None,
           thr, valid_ratio: float = 1.0, challenge_error: str | None = None,
           sync: float | None = None, require_sync: bool = False) -> Decision:
    reasons = face_gate(face, thr, valid_ratio)
    if challenge_error:
        reasons.append(challenge_error)
    if lip is not None and lip.challenge_score < thr.challenge_thr:
        reasons.append("CHALLENGE_MISMATCH")
    if require_sync and (sync is None or sync < thr.sync_thr):
        reasons.append("AV_SYNC_FAIL")
    if personal is None or personal.score < thr.personal_thr:
        reasons.append("PERSONAL_MISMATCH")
    reasons.sort(key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else len(REASON_ORDER))

    scores = {"face": face.similarity if face else None, "face_min": face.min_similarity if face else None,
              "challenge": lip.challenge_score if lip else None,
              "challenge_pred": list(lip.pred_words) if lip else None, "challenge_method": lip.method if lip else None,
              "personal": personal.score if personal else None,
              "personal_method": personal.method if personal else None, "sync": sync,
              "skipped": [] if lip else ["lipreading"]}
    return Decision(accepted=not reasons, reasons=reasons, scores=scores,
                    fused_score=fused_score(scores, thr.fusion_weights))
