import numpy as np

from src.common.types import Utterance
from src.datasets.grid import cut_segment, digit_segments, index_files, parse_align, speaker_id

ALIGN = """0 23750 sil
23750 29500 bin
29500 34000 blue
34000 35500 at
35500 41000 f
41000 47250 two
47250 53000 now
53000 74500 sil
"""


def test_parse_align_converts_to_frames(tmp_path):
    p = tmp_path / "bbaf2n.align"
    p.write_text(ALIGN)
    rows = parse_align(p)
    assert rows[0] == (0.0, 23.75, "sil")
    assert digit_segments(rows) == [(2, 41.0, 47.25)]


def test_speaker_id_and_index(tmp_path):
    (tmp_path / "align" / "s7").mkdir(parents=True)
    (tmp_path / "align" / "s7" / "bbaf2n.align").write_text(ALIGN)
    (tmp_path / "video" / "s7").mkdir(parents=True)
    (tmp_path / "video" / "s7" / "bbaf2n.mpg").write_bytes(b"")
    assert speaker_id(tmp_path / "video" / "s7") == "G07"
    assert speaker_id(tmp_path / "video") is None
    assert set(index_files(tmp_path, {".mpg"})) == {("G07", "bbaf2n")}
    assert set(index_files(tmp_path, {".align"})) == {("G07", "bbaf2n")}


def test_cut_segment_with_margin():
    T = 75
    u = Utterance(roi=np.arange(T)[:, None, None].repeat(4, 1).repeat(4, 2).astype(np.uint8),
                  lip_lm=np.zeros((T, 40, 2), np.float32), valid=np.ones(T, bool),
                  utt_type="digit", label="", speaker_id="G07")
    seg = cut_segment(u, 41.0, 47.25, margin=2, label="2")
    assert seg.label == "2" and seg.num_frames == 50 - 39  # floor(41)-2 ~ ceil(47.25)+2
    assert seg.roi[0, 0, 0] == 39 and seg.meta["segment_frames"] == [39, 50]
    edge = cut_segment(u, 0.0, 3.0, margin=2)
    assert edge.meta["segment_frames"] == [0, 5]
