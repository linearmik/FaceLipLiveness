import sys
import types

import numpy as np
import pytest

from src.fusion import decide, face_gate, reason_text
from src.auth.segment import split_challenge
from src.common.config import load_thresholds
from src.common.types import Challenge, FaceScore, FrameResult, PersonalScore, Utterance
from src.personalization import DTWPersonalizer


def utt(n, seed=0, label="3", utt_type="digit", meta=None):
    rng = np.random.default_rng(seed)
    lm = rng.normal(0, 0.1, (n, 40, 2)).astype(np.float32)
    return Utterance(roi=np.zeros((n, 96, 96), np.uint8), lip_lm=lm, valid=np.ones(n, bool), utt_type=utt_type,
                     label=label, speaker_id="S001", meta=meta or {})


def test_split_challenge_cuts_by_onsets():
    u = utt(100, label="372", utt_type="challenge")
    segs = split_challenge(u, [3, 7, 2], [0.5, 1.5, 2.5], [1.0, 1.0, 1.0], tail_sec=0.5, delay_sec=0.2)
    assert [s.label for s in segs] == ["3", "7", "2"]
    assert [s.num_frames for s in segs] == [25, 25, 33]  # 마지막은 꼬리 0.5초 포함, 영상 끝에서 잘림
    assert np.array_equal(segs[1].lip_lm, u.lip_lm[42:67])
    assert all(s.meta["prompt_onsets_sec"] == [0.0] and s.utt_type == "digit" for s in segs)


def test_decide_rules():
    thr = load_thresholds()
    good_face = FaceScore("S001", 0.8, 0.7, True)
    ok = PersonalScore("S001", 0.1, 0.9, True, "dtw")
    d = decide(good_face, None, ok, thr)
    assert d.accepted and d.scores["skipped"] == ["lipreading"] and d.fused_score is not None
    assert decide(FaceScore("S001", 0.1, 0.0, False), None, ok, thr).reasons[0] == "FACE_MISMATCH"
    assert "FACE_SWITCHED" in decide(FaceScore("S001", 0.8, 0.1, False), None, ok, thr).reasons
    assert "PERSONAL_MISMATCH" in decide(good_face, None, PersonalScore("S001", 1, 0.1, False, "dtw"), thr).reasons
    assert decide(good_face, None, ok, thr, challenge_error="CHALLENGE_REUSED").reasons == ["CHALLENGE_REUSED"]
    assert "FACE_TRACKING_LOST" in decide(good_face, None, ok, thr, valid_ratio=0.5).reasons


def test_fusion_gate_order_and_text():
    thr = load_thresholds()
    ok = PersonalScore("S001", 0.0, 0.99, True, "voice")
    assert face_gate(FaceScore("S001", 0.9, 0.9, True), thr) == []
    assert face_gate(None, thr, valid_ratio=0.0) == ["FACE_TRACKING_LOST", "FACE_MISMATCH"]
    # 사유는 판정 순서대로
    d = decide(FaceScore("S001", 0.1, 0.0, False), None, None, thr, challenge_error="CHALLENGE_REUSED",
               sync=0.0, require_sync=True)
    assert d.reasons == ["FACE_MISMATCH", "CHALLENGE_REUSED", "AV_SYNC_FAIL", "PERSONAL_MISMATCH"]
    assert reason_text("FACE_MISMATCH") != "FACE_MISMATCH" and reason_text("UNKNOWN") == "UNKNOWN"
    # 입-소리 동기는 융합 점수에 넣지 않는다
    d1 = decide(FaceScore("S001", 0.9, 0.9, True), None, ok, thr, sync=5.0, require_sync=True)
    d2 = decide(FaceScore("S001", 0.9, 0.9, True), None, ok, thr, sync=2.0, require_sync=True)
    assert d1.accepted and d1.fused_score == pytest.approx(d2.fused_score)


def test_audit_log_adds_new_columns_to_old_db(tmp_path):
    import sqlite3

    from src.common.types import Decision
    from src.fusion import log_decision
    db = tmp_path / "audit.sqlite"
    with sqlite3.connect(db) as con:  # 예전 스키마 (sync_score, fused_score 없음)
        con.execute("CREATE TABLE audit_log (id INTEGER PRIMARY KEY, ts REAL, user_id TEXT, mode TEXT,"
                    " challenge_id TEXT, face_sim REAL, challenge_score REAL, personal_score REAL, accepted INTEGER,"
                    " reasons TEXT, templates_updated INTEGER)")
    d = Decision(False, ["AV_SYNC_FAIL"], {"face": 0.8, "challenge": 1.0, "personal": 0.9, "sync": 1.2}, 0.87)
    log_decision(db, "S001", "c1", d)
    log_decision(db, "S001", "c2", d)
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT challenge_id, sync_score, fused_score, reasons FROM audit_log").fetchall()
    assert rows == [("c1", 1.2, 0.87, "AV_SYNC_FAIL"), ("c2", 1.2, 0.87, "AV_SYNC_FAIL")]


def test_dtw_template_update_keeps_base_and_roundtrips(tmp_path):
    p = DTWPersonalizer()
    p.enroll("S001:3", [utt(10, i) for i in range(3)])
    base = [t.copy() for t in p.templates["S001:3"]]
    for k in range(5):
        p.add_templates("S001:3", [utt(10, 10 + k)], max_templates=5)
    ts = p.templates["S001:3"]
    assert len(ts) == 5 and all(np.array_equal(a, b) for a, b in zip(ts[:3], base))
    p.save(tmp_path / "t.npz")
    q = DTWPersonalizer.load(tmp_path / "t.npz")
    assert q.n_base["S001:3"] == 3 and len(q.templates["S001:3"]) == 5
    assert all(np.array_equal(a, b) for a, b in zip(q.templates["S001:3"], ts))


def test_dtw_posvel_needs_stats_and_scores():
    with pytest.raises(ValueError):
        DTWPersonalizer(feat="posvel")
    p = DTWPersonalizer(feat="posvel", mu=np.zeros(160), sd=np.ones(160))
    p.enroll("S001:3", [utt(10, i) for i in range(3)])
    assert p.templates["S001:3"][0].shape[1] == 160
    assert 0.0 < p.score("S001:3", utt(11, 9)).score <= 1.0


def test_authenticator_flow_and_update(tmp_path, monkeypatch):
    fake = types.ModuleType("src.face")
    fake.enroll = lambda user_id, faces: None
    fake.verify = lambda user_id, faces: FaceScore(user_id, 0.9, 0.85, True)
    monkeypatch.setitem(sys.modules, "src.face", fake)
    import src
    monkeypatch.setattr(src, "face", fake, raising=False)
    import src.lipreading
    monkeypatch.setattr(src.lipreading, "predict", lambda *a, **k: None)  # 립리딩은 따로 테스트 (여기서는 건너뜀)
    from src.auth import Authenticator
    auth = Authenticator(personalizer=DTWPersonalizer(threshold=0.0), templates_path=tmp_path / "lip.npz",
                         audit_path=tmp_path / "audit.sqlite")
    auth.thr.personal_thr = 0.0
    auth.enroll("S001", [np.zeros(1)], digit_utts={d: [utt(25, 10 * d + i, str(d)) for i in range(3)] for d in range(10)})
    frames = [FrameResult(face_found=True, timestamp=i / 25, aligned_face=np.zeros((112, 112, 3), np.uint8),
                          sharpness=50.0, yaw=0.0) for i in range(100)]
    ch = Challenge("c1", [3, 7, 2], "삼 칠 이", 1.0, 0.0, float("inf"))
    d, updated = auth.authenticate("S001", utt(100, 5, "372", "challenge"), frames, ch, [0.5, 1.5, 2.5], [1.0] * 3)
    assert d.accepted and updated and len(d.scores["personal_per_digit"]) == 3
    assert len(auth.personal.templates["S001:7"]) == 4
    import sqlite3
    with sqlite3.connect(tmp_path / "audit.sqlite") as con:
        assert con.execute("SELECT accepted, templates_updated FROM audit_log").fetchall() == [(1, 1)]
    d2, up2 = auth.authenticate("S001", utt(100, 6, "372", "challenge"), frames, ch, [0.5, 1.5, 2.5], [1.0] * 3,
                                update=False)
    assert not up2 and len(auth.personal.templates["S001:7"]) == 4


def test_warmup_lipreading_falls_back_to_mar(monkeypatch, capsys):
    pytest.importorskip("torch")
    import importlib
    lp = importlib.import_module("src.lipreading.predict")  # src.lipreading.predict 는 함수 이름과 겹침
    from src.auth import Authenticator
    monkeypatch.setattr(lp, "checkpoint_candidates", lambda pc: ["a.pt", "b.pt"])
    monkeypatch.setattr(lp, "_default_classifier", lambda ckpt: None)
    assert Authenticator._warmup_lipreading() == "mar"
    assert "MAR" in capsys.readouterr().out
    monkeypatch.setattr(lp, "_default_classifier", lambda ckpt: object() if ckpt == "b.pt" else None)
    assert Authenticator._warmup_lipreading() == "b.pt"
