import importlib.util
from pathlib import Path

from src.common.config import load_thresholds
from src.common.types import Decision
from src.fusion import log_decision

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("eval_realtime", ROOT / "scripts/eval_realtime.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_eval_realtime_rates(tmp_path):
    db = tmp_path / "audit.sqlite"
    good = {"face": 0.7, "face_min": 0.6, "challenge": 1.0, "personal": 0.9, "sync": 3.0}
    # 본인 3번: 통과 2, 립리딩 거부 1 / 타인 2번: 얼굴 거부 1, 목소리만 통과하고 나머지 거부 1
    log_decision(db, "S001", "c", Decision(True, [], good, 0.8), actual_user="S001")
    log_decision(db, "S001", "c", Decision(True, [], good, 0.8), actual_user="S001")
    log_decision(db, "S001", "c", Decision(False, ["CHALLENGE_MISMATCH"], {**good, "challenge": 0.33}, 0.6),
                 actual_user="S001")
    log_decision(db, "S001", "-", Decision(False, ["FACE_MISMATCH"], {"face": 0.1, "face_min": 0.0}, 0.1),
                 actual_user="S002")
    log_decision(db, "S001", "c", Decision(False, ["FACE_MISMATCH", "AV_SYNC_FAIL"],
                                           {"face": 0.2, "face_min": 0.1, "challenge": 1.0, "personal": 0.85,
                                            "sync": 1.0}, 0.5), actual_user="S002")
    log_decision(db, "S001", "c", Decision(True, [], good, 0.8))  # --actual 없이 돌린 기록은 평가에서 뺀다
    m = _script()
    rows = m.load_rows(db)
    assert len(rows) == 5
    text = m.report(rows, load_thresholds())
    assert "본인 3번, 타인 2번" in text
    assert "본인 거부율 33% (1/3), 타인 통과율 0% (0/2)" in text
    face = next(x for x in text.splitlines() if x.startswith("| 얼굴 |"))
    assert "| 0% (0/3) | 0% (0/2) |" in face and "갈림" in face
    voice = next(x for x in text.splitlines() if x.startswith("| 목소리 |"))
    assert "| 0% (0/3) | 100% (1/1) |" in voice   # 타인 1번은 얼굴에서 끝나 목소리 기록 없음
    assert "| 화면의 단어와 입 모양이 다릅니다 (`CHALLENGE_MISMATCH`) | 1 |" in text
    assert "| S002 | S001 | 2 | 0 |" in text
    assert "단어별 기록이 없습니다" in text


def test_eval_realtime_lipreading_per_word(tmp_path):
    from src.challenge.vocab import load_vocab
    words = load_vocab()[0]
    other = len(words)
    db = tmp_path / "audit.sqlite"
    base = {"face": 0.8, "face_min": 0.8, "personal": 0.9, "sync": 3.0, "challenge_method": "model"}
    # 단어 0 은 두 번 다 맞힘, 단어 1 은 3번째 자리에서 "그 외" 로 틀림
    for pred, probs in [([0, 2, 1], [0.9, 0.8, 0.7]), ([0, 2, other], [0.8, 0.6, 0.05])]:
        s = {**base, "challenge": 0.5, "challenge_words": [0, 2, 1], "challenge_pred": pred,
             "challenge_word_probs": probs}
        log_decision(db, "S001", "c", Decision(pred[2] == 1, [], s, 0.8), actual_user="S001")
    m = _script()
    rows = m.load_rows(db)
    assert rows[1]["challenge_pred"] == f"0,2,{other}" and rows[1]["challenge_word_probs"] == "0.8000,0.6000,0.0500"
    text = m.report(rows, load_thresholds())
    w1 = next(x for x in text.splitlines() if x.startswith(f"| {words[1]} |"))
    assert w1 == f"| {words[1]} | 2 | 50% (1/2) | 0.38 | 그 외 1 |"
    assert f"| {words[0]} | 2 | 100% (2/2) | 0.85 | - |" in text
    assert "| 3번째 | 50% (1/2) | 0.38 |" in text and "| 1번째 | 100% (2/2) | 0.85 |" in text
