# 감사로그 (SQLite), 영상과 이미지는 저장하지 않음
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from src.common.types import Decision

SCHEMA = """CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY, ts REAL, user_id TEXT, mode TEXT, challenge_id TEXT, face_sim REAL,
    challenge_score REAL, personal_score REAL, sync_score REAL, fused_score REAL, accepted INTEGER, reasons TEXT,
    templates_updated INTEGER, face_min REAL, actual_user TEXT, challenge_method TEXT, challenge_words TEXT,
    challenge_pred TEXT, challenge_word_probs TEXT)"""
# 예전 DB에는 없는 컬럼. actual_user: 실제로 카메라 앞에 있던 사람 (실시간 평가에서 본인/타인 구분, 평소에는 비움)
# challenge_*: 립리딩 단어별 결과, 쉼표 구분 (단어 번호, 인식한 번호, 정답 단어 확률). 단어 수 = "그 외", -1 = MAR 탈락
ADDED = {"sync_score": "REAL", "fused_score": "REAL", "face_min": "REAL", "actual_user": "TEXT",
         "challenge_method": "TEXT", "challenge_words": "TEXT", "challenge_pred": "TEXT", "challenge_word_probs": "TEXT"}


def _join(v, fmt: str = "{}") -> str | None:
    return None if v is None else ",".join(fmt.format(x) for x in v)


def _migrate(con: sqlite3.Connection) -> None:
    have = {row[1] for row in con.execute("PRAGMA table_info(audit_log)")}
    for name, kind in ADDED.items():
        if name not in have:
            con.execute(f"ALTER TABLE audit_log ADD COLUMN {name} {kind}")


def log_decision(db_path: str | Path, user_id: str, challenge_id: str, d: Decision,
                 templates_updated: bool = False, mode: str = "1:1", actual_user: str | None = None) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute(SCHEMA)
        _migrate(con)
        con.execute("INSERT INTO audit_log (ts, user_id, mode, challenge_id, face_sim, challenge_score, personal_score,"
                    " sync_score, fused_score, accepted, reasons, templates_updated, face_min, actual_user,"
                    " challenge_method, challenge_words, challenge_pred, challenge_word_probs)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.time(), user_id, mode, challenge_id, d.scores.get("face"), d.scores.get("challenge"),
                     d.scores.get("personal"), d.scores.get("sync"), d.fused_score, int(d.accepted),
                     ",".join(d.reasons), int(templates_updated), d.scores.get("face_min"), actual_user,
                     d.scores.get("challenge_method"), _join(d.scores.get("challenge_words")),
                     _join(d.scores.get("challenge_pred")), _join(d.scores.get("challenge_word_probs"), "{:.4f}")))
