import numpy as np

from src.common.types import Utterance
from src.lipreading.inputs import CLIP_FRAMES, extract_clip, to_olkavs_tensor
from src.lipreading.probe import centroid_predict, evaluate


def make_utt(n: int, meta=None) -> Utterance:
    roi = (np.arange(n, dtype=np.uint8)[:, None, None] * np.ones((1, 96, 96), np.uint8))
    return Utterance(roi=roi, lip_lm=np.zeros((n, 40, 2), np.float32), valid=np.ones(n, bool),
                     utt_type="digit", label="3", speaker_id="S001", meta=meta or {})


def test_extract_clip_centers_on_prompt():
    utt = make_utt(100, {"prompt_onsets_sec": [1.0], "prompt_durations_sec": [1.0]})  # 중심 1.5초 = 37.5프레임
    clip = extract_clip(utt)
    assert clip.shape == (CLIP_FRAMES, 96, 96)
    assert abs(float(clip[CLIP_FRAMES // 2, 0, 0]) - 37.5) <= 1


def test_extract_clip_without_meta_uses_center():
    clip = extract_clip(make_utt(100))
    assert abs(float(clip[CLIP_FRAMES // 2, 0, 0]) - 50) <= 1


def test_extract_clip_pads_short_utterance_with_edge_frames():
    clip = extract_clip(make_utt(10))
    assert clip.shape[0] == CLIP_FRAMES
    assert clip.min() >= 0 and clip.max() <= 9


def test_to_olkavs_tensor_shape_and_standardization():
    clip = np.random.default_rng(0).integers(0, 255, (CLIP_FRAMES, 96, 96)).astype(np.uint8)
    for size in (96, 224):
        x = to_olkavs_tensor(clip, size)
        assert x.shape == (3, CLIP_FRAMES, size, size)
        assert abs(float(x.mean())) < 1e-3 and abs(float(x.std()) - 1) < 1e-2


def _synthetic(n_per=6, groups=3, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(10, 64))
    x, y, g = [], [], []
    for gi in range(groups):
        for c in range(10):
            for _ in range(n_per // groups or 1):
                x.append(centers[c] + rng.normal(scale=noise, size=64))
                y.append(c)
                g.append(gi)
    return np.array(x), np.array(y), np.array(g)


def test_evaluate_separable_features_scores_high():
    x, y, g = _synthetic()
    res = evaluate(x, y, g)
    assert res["centroid_acc"] > 0.9 and res["linear_acc"] > 0.9
    assert res["n_groups"] == 3 and res["n"] == len(y)


def test_evaluate_random_features_is_near_chance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 64))
    y = np.tile(np.arange(10), 30)
    g = np.repeat(np.arange(3), 100)
    res = evaluate(x, y, g)
    assert res["centroid_acc"] < 0.3 and res["linear_acc"] < 0.3


def test_centroid_ignores_classes_missing_in_train():
    x, y, _ = _synthetic(n_per=3, groups=3)
    keep = y != 4
    pred = centroid_predict(x[keep], y[keep], x)
    assert 4 not in set(pred.tolist())
