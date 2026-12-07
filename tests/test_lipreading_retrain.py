import io
import tarfile
import zipfile

import numpy as np

from src.lipreading.release import latest_tag, next_tag
from src.lipreading.retrain import gate, import_archive, raw_target, wrong_words


def test_raw_target_accepts_recorder_layout_only():
    assert str(raw_target("S004/20261210_s1/word_3_r1.mp4")) == "S004/20261210_s1/word_3_r1.mp4"
    assert str(raw_target("data/raw/S004/s1/word_3_r1.wav")) == "S004/s1/word_3_r1.wav"   # 앞 폴더는 무시
    assert raw_target("S004/s1/notes.txt") is None                                       # 녹화 파일 아님
    assert raw_target("S004/../../evil/x.mp4") is None                                   # 화자 자리가 S<번호> 아님
    assert raw_target("S004/s1/.hidden.mp4") is None
    assert raw_target("word_3_r1.mp4") is None


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_import_archive_copies_new_files_and_ignores_unsafe(tmp_path):
    arc = tmp_path / "S004_raw.tar.gz"
    arc.write_bytes(_tar({"S004/s1/word_3_r1.mp4": b"v", "S004/s1/word_3_r1.wav": b"a",
                          "../../outside.mp4": b"x", "S004/s1/run.py": b"x"}))
    raw = tmp_path / "raw"
    (raw / "S004/s1").mkdir(parents=True)
    (raw / "S004/s1/word_3_r1.wav").write_bytes(b"old")
    c = import_archive(arc, raw)
    assert c == {"copied": 1, "exists": 1, "ignored": 2}
    assert (raw / "S004/s1/word_3_r1.mp4").read_bytes() == b"v"
    assert (raw / "S004/s1/word_3_r1.wav").read_bytes() == b"old"   # 이미 있으면 덮어쓰지 않음
    assert not (tmp_path / "outside.mp4").exists()


def test_import_archive_zip(tmp_path):
    arc = tmp_path / "S005.zip"
    with zipfile.ZipFile(arc, "w") as z:
        z.writestr("S005/s1/challenge_123_r1.json", "{}")
    assert import_archive(arc, tmp_path / "raw")["copied"] == 1


def test_release_tags():
    tags = ["lipreading-v1", "lipreading-v10", "lipreading-v2", "face-v3"]
    assert latest_tag(tags, "lipreading-v") == "lipreading-v10"    # 문자열이 아니라 번호 순
    assert next_tag(tags, "lipreading-v") == "lipreading-v11"
    assert next_tag([], "lipreading-v") == "lipreading-v1" and latest_tag([], "lipreading-v") is None


def test_wrong_words_differ_from_challenge():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = wrong_words([3, 7, 1], 8, rng)
        assert len(set(w)) == 3 and not set(w) & {3, 7, 1}


def test_gate():
    rules = {"margin": 0.05, "min_genuine_pass": 0.3, "max_wrong_pass": 0.05}
    prev = {"genuine_pass": 0.60, "other_as_word": 0.20}
    assert gate({"genuine_pass": 0.57, "wrong_pass": 0.0, "other_as_word": 0.22}, prev, rules)[0]   # 흔들림 안
    ok, why = gate({"genuine_pass": 0.50, "wrong_pass": 0.0, "other_as_word": 0.20}, prev, rules)
    assert not ok and "챌린지 통과" in why[0]
    assert not gate({"genuine_pass": 0.70, "wrong_pass": 0.0, "other_as_word": 0.30}, prev, rules)[0]
    assert not gate({"genuine_pass": 0.90, "wrong_pass": 0.10, "other_as_word": 0.0}, None, rules)[0]  # 보안 기준
    assert gate({"genuine_pass": 0.40, "wrong_pass": 0.0, "other_as_word": 0.5}, None, rules)[0]       # 첫 배포
    assert not gate({"genuine_pass": 0.0, "wrong_pass": 0.0, "other_as_word": 0.0}, None, rules)[0]    # 최소 통과율
