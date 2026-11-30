import numpy as np

from src.common.config import load_config
from src.common.types import Utterance
from src.lipreading.figures import measure_layers, plot_architecture, plot_clip_montage
from src.lipreading.inputs import clip_indices, extract_clip


def utt(n=75):
    roi = (np.arange(n) % 256).astype(np.uint8)[:, None, None] * np.ones((1, 96, 96), np.uint8)
    return Utterance(roi, np.zeros((n, 40, 2), np.float32), np.ones(n, bool), "digit", "3", "S001",
                     meta={"prompt_onsets_sec": [1.0], "prompt_durations_sec": [1.0]})


def test_clip_indices_match_extract_clip():
    u = utt()
    assert np.array_equal(u.roi[clip_indices(u, 29, 5)], extract_clip(u, 29, 5))


def test_measure_layers_matches_model_shapes():
    cfg = load_config("lipreading")
    layers = {L["name"]: L for L in measure_layers(cfg)}
    assert layers["2D ResNet-18"]["shape"] == f"{cfg['clip_frames']} × 512"
    assert layers["Classifier"]["shape"] == str(cfg["num_classes"])
    assert layers["2D ResNet-18"]["params"] > 10_000_000


def test_figures_are_written(tmp_path):
    cfg = load_config("lipreading")
    assert plot_architecture(cfg, tmp_path / "a.png").stat().st_size > 0
    assert plot_clip_montage(utt(), 3, cfg, tmp_path / "m.png").stat().st_size > 0
