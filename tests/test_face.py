import numpy as np
import pytest

from src.face import matcher, store


def _fake_embed(faces):
    # 얼굴 한 장을 값 하나로 대표하는 가짜 임베딩 (512차원, 정규화)
    out = np.zeros((len(faces), 512), dtype=np.float32)
    for i, f in enumerate(faces):
        out[i, int(f.mean()) % 512] = 1.0
    return out


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    db_file = tmp_path / "db.npz"
    monkeypatch.setattr(store, "_db_path", lambda: db_file)
    monkeypatch.setattr(matcher, "embed", _fake_embed)
    yield db_file


def _face(v):
    return np.full((112, 112, 3), v, dtype=np.uint8)


def test_enroll_and_verify_same_person():
    matcher.enroll("S001", [_face(10), _face(10)])
    res = matcher.verify("S001", [_face(10), _face(10)])
    assert res.similarity == pytest.approx(1.0)
    assert res.passed


def test_verify_different_person_fails():
    matcher.enroll("S001", [_face(10)])
    res = matcher.verify("S001", [_face(200)])
    assert not res.passed


def test_identify_returns_best_match():
    matcher.enroll("S001", [_face(10)])
    matcher.enroll("S002", [_face(200)])
    top = matcher.identify([_face(200)], top_k=1)
    assert top[0][0] == "S002"