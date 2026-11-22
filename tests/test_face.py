from pathlib import Path

import cv2
import numpy as np
import pytest

from src.face import embed, matcher, store
from src.preprocess import geometry as G
from src.preprocess.landmarker import FaceLandmarker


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
# 사진 구조: tests/fixtures/face/<사람>/*.jpg (scripts/eval_face.py 와 같음)
ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "face"
MODEL = ROOT / "models" / "face_landmarker.task"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _photos() -> dict[str, list[Path]]:
    if not FIX.exists():
        return {}
    out = {}
    for d in sorted(p for p in FIX.iterdir() if p.is_dir()):
        imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
        if imgs:
            out[d.name] = imgs
    return out


PHOTOS = _photos()
has_real_data = (MODEL.exists() and len(PHOTOS) >= 2
                 and any(len(v) >= 2 for v in PHOTOS.values()))


def _aligned(path, lmk):
    img = cv2.imread(str(path))
    assert img is not None, f"이미지를 읽을 수 없습니다: {path}"
    lm, _ = lmk.detect(img)
    assert lm is not None, f"얼굴을 찾지 못했습니다: {path.parent.name}/{path.name}"
    aligned = G.align_face(img, G.get_kps5(lm))
    assert aligned is not None, f"정렬에 실패했습니다: {path.parent.name}/{path.name}"
    return aligned


@pytest.mark.skipif(not has_real_data, reason="모델 또는 테스트 사진(2명 이상, 한 명은 2장 이상)이 없음")
def test_real_same_person_scores_higher_than_other():
    # 사람마다 앞 2장(본인 쌍)과 다른 사람들의 첫 장(타인)을 비교
    with FaceLandmarker(MODEL, video_mode=False) as lmk:
        same_pairs = {name: [_aligned(p, lmk) for p in imgs[:2]]
                      for name, imgs in PHOTOS.items() if len(imgs) >= 2}
        firsts = {name: _aligned(imgs[0], lmk) for name, imgs in PHOTOS.items()}

    for name, (a, b) in same_pairs.items():
        others = [f for o, f in firsts.items() if o != name]
        e = embed([a, b, *others])
        assert e.shape == (2 + len(others), 512)
        same = float(e[0] @ e[1])
        diff = float(max(e[0] @ e[k] for k in range(2, len(e))))
        print(f"\n{name}: 같은 사람 {same:.3f}, 가장 비슷한 다른 사람 {diff:.3f}")
        assert same > diff, f"{name}: 본인 유사도 {same:.3f} <= 타인 최대 {diff:.3f}"
