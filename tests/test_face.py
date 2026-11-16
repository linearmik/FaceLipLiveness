from pathlib import Path

import cv2

from src.face import embed
from src.preprocess import geometry as G
from src.preprocess.landmarker import FaceLandmarker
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
    
# ---- 실제 모델 테스트 (사진과 모델 파일이 있을 때만 실행) ----
ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "face"
MODEL = ROOT / "models" / "face_landmarker.task"
PHOTOS = {
    "same1": FIX / "same_a_1.jpg",
    "same2": FIX / "same_a_2.jpg",
    "other": FIX / "other_b_1.jpg",
}
has_real_data = MODEL.exists() and all(p.exists() for p in PHOTOS.values())


def _aligned(path, lmk):
    img = cv2.imread(str(path))
    assert img is not None, f"이미지를 읽을 수 없습니다: {path}"
    lm, _ = lmk.detect(img)
    assert lm is not None, f"얼굴을 찾지 못했습니다: {path.name}"
    aligned = G.align_face(img, G.get_kps5(lm))
    assert aligned is not None, f"정렬에 실패했습니다: {path.name}"
    return aligned


@pytest.mark.skipif(not has_real_data, reason="모델 또는 테스트 사진이 없음")
def test_real_same_person_scores_higher_than_other():
    with FaceLandmarker(MODEL, video_mode=False) as lmk:
        faces = [_aligned(PHOTOS[k], lmk) for k in ("same1", "same2", "other")]

    e = embed(faces)
    assert e.shape == (3, 512)

    same = float(e[0] @ e[1])
    diff = float(e[0] @ e[2])
    print(f"\n같은 사람 {same:.3f}, 다른 사람 {diff:.3f}")
    assert same > diff