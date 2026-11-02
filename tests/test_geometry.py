import numpy as np

from src.preprocess import geometry as G
from src.preprocess.pipeline import _forward_fill, _target_source_indices


def make_landmarks(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lm = rng.uniform(150, 250, size=(478, 2)).astype(np.float32)
    lm[33], lm[263] = (140, 150), (260, 150)
    lm[468], lm[473] = (165, 150), (235, 150)
    lm[1] = (200, 200)
    lm[61], lm[291] = (170, 240), (230, 240)
    return lm


def transform(lm, angle_deg, scale, shift):
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (lm @ R.T * scale + shift).astype(np.float32)


def test_lip_idx_has_40_unique_points():
    assert len(G.LIP_IDX) == 40 == len(set(G.LIP_IDX.tolist()))


def test_normalize_is_invariant_to_similarity_transform():
    lm = make_landmarks()
    base = G.normalize_lip_landmarks(lm)
    moved = G.normalize_lip_landmarks(transform(lm, angle_deg=15, scale=1.7, shift=(40, -20)))
    np.testing.assert_allclose(base, moved, atol=1e-4)


def test_normalize_centers_mouth():
    out = G.normalize_lip_landmarks(make_landmarks())
    corners = out[np.searchsorted(G.LIP_IDX, [61, 291])]
    np.testing.assert_allclose(corners.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(corners[:, 1], 0.0, atol=1e-5)


def test_kps5_order_is_left_to_right_regardless_of_index_order():
    lm = make_landmarks()
    lm[468], lm[473] = lm[473].copy(), lm[468].copy()
    kps = G.get_kps5(lm)
    assert kps[0, 0] < kps[1, 0] and kps[3, 0] < kps[4, 0]


def test_lip_roi_puts_mouth_center_in_middle():
    lm = make_landmarks()
    img = np.zeros((400, 400), np.uint8)
    cx, cy = ((lm[61] + lm[291]) / 2).astype(int)
    img[cy - 2:cy + 3, cx - 2:cx + 3] = 255
    roi = G.crop_lip_roi(img, lm)
    assert roi.shape == (96, 96)
    ys, xs = np.nonzero(roi > 128)
    assert abs(xs.mean() - 48) < 2 and abs(ys.mean() - 48) < 2


def test_align_face_shape():
    out = G.align_face(np.full((400, 400, 3), 128, np.uint8), G.get_kps5(make_landmarks()))
    assert out.shape == (112, 112, 3)


def test_sharpness_ignores_hair_region():
    rng = np.random.default_rng(0)
    face = np.full((112, 112), 128, np.uint8)
    hairy = face.copy()
    hairy[:30] = rng.integers(0, 255, size=(30, 112))
    assert G.face_sharpness(hairy) == G.face_sharpness(face)


def test_forward_fill():
    arr = np.array([0, 5, 0, 0, 7, 0])
    valid = np.array([False, True, False, False, True, False])
    np.testing.assert_array_equal(_forward_fill(arr, valid), [5, 5, 5, 5, 7, 7])


def test_resample_30_to_25fps():
    idx = _target_source_indices(n_src=60, src_fps=30.0)
    assert len(idx) == 50 and idx[0] == 0 and idx[-1] <= 59
    assert all(b >= a for a, b in zip(idx, idx[1:]))
