from pathlib import Path

from src.common.config import load_config, load_thresholds
from src.data import build_index, parse_record, split_by_speaker
from src.personalization import DTWPersonalizer, Personalizer


def test_thresholds_file_matches_defaults():
    t = load_thresholds()
    assert t.face_thr == 0.40 and t.valid_ratio_min == 0.8
    assert abs(sum(t.fusion_weights.values()) - 1.0) < 1e-9


def test_model_configs_load():
    for name in ("face", "lipreading", "personalization"):
        assert load_config(name)["checkpoint_dir"].startswith("models/")


def test_parse_record(tmp_path: Path):
    p = tmp_path / "S001" / "20261105_s1" / "fixed_S002_r3.npz"
    p.parent.mkdir(parents=True)
    p.touch()
    r = parse_record(p, tmp_path)
    assert (r.speaker_id, r.utt_type, r.label, r.repeat) == ("S001", "fixed", "S002", 3)
    assert parse_record(tmp_path / "S001" / "20261105_s1" / "meta.npz", tmp_path) is None


def test_split_by_speaker_has_no_leak(tmp_path: Path):
    for s in range(10):
        p = tmp_path / f"S{s:03d}" / "d" / "digit_3_r1.npz"
        p.parent.mkdir(parents=True)
        p.touch()
    sp = split_by_speaker(build_index(tmp_path), 0.2, 0.2)
    ids = {k: {r.speaker_id for r in v} for k, v in sp.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])


def test_dtw_follows_personalizer_protocol():
    m: Personalizer = DTWPersonalizer()
    assert m.method == "dtw"
