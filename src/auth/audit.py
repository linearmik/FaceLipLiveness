# 감사로그 (SQLite), 영상과 이미지는 저장하지 않음
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from src.common.types import Decision

SCHEMA = """CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY, ts REAL, user_id TEXT, mode TEXT, challenge_id TEXT, face_sim REAL,
    challenge_score REAL, personal_score REAL, accepted INTEGER, reasons TEXT, templates_updated INTEGER)"""


def log_decision(db_path: str | Path, user_id: str, challenge_id: str, d: Decision,
                 templates_updated: bool = False, mode: str = "1:1") -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        con.execute(SCHEMA)
        con.execute("INSERT INTO audit_log (ts, user_id, mode, challenge_id, face_sim, challenge_score, personal_score,"
                    " accepted, reasons, templates_updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.time(), user_id, mode, challenge_id, d.scores.get("face"), d.scores.get("challenge"),
                     d.scores.get("personal"), int(d.accepted), ",".join(d.reasons), int(templates_updated)))
