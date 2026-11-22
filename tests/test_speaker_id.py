import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.speaker_id.aihub import (
    box_at,
    crop_resize,
    find_pairs,
    parse_stem,
    run,
    sample_indices,
    select_pairs,
)


def test_sample_indices_fixed_length_and_clipped():
    idx = sample_indices(1.0, 2.0, 30, 16, n_frames=1000)
    assert len(idx) == 16 and idx[0] == 30 and idx[-1] == 59 and np.all(np.diff(idx) >= 0)
    short = sample_indices(1.0, 1.1, 30, 16, n_frames=1000)   # 3프레임짜리 구간 -> 반복으로 16개
    assert len(short) == 16 and set(short) <= {30, 31, 32}
    over = sample_indices(9.0, 12.0, 30, 16, n_frames=300)    # bbox 리스트(300) 밖 -> 마지막 번호로
    assert over.max() == 299


def test_crop_resize_clips_box_to_image():
    frame = np.zeros((100, 200, 3), np.uint8)
    out = crop_resize(frame, np.array([-50, -20, 250, 90], np.float32), 32)
    assert out.shape == (32, 32) and out.dtype == np.uint8   # 기본 흑백
    assert crop_resize(frame, np.array([0, 0, 50, 50], np.float32), 32, "rgb").shape == (32, 32, 3)
    with pytest.raises(ValueError):   # 중심이 화면 밖 = 좌표 순서가 틀린 것
        crop_resize(frame, np.array([10, 150, 50, 300], np.float32), 32)


def test_box_at_uses_nearest_valid():
    boxes = np.array([[0, 0, 10, 10], [np.nan] * 4, [np.nan] * 4, [5, 5, 20, 20]], np.float32)
    assert box_at(boxes, 2).tolist() == [5, 5, 20, 20]
    assert box_at(boxes, 99).tolist() == [5, 5, 20, 20]


def test_parse_stem():
    assert parse_stem("lip_J_1_F_02_C032_A_010") == ("C032", "A")
    assert parse_stem("something_else") is None


def _fake_dataset(root: Path, speakers=("C001", "C002"), angles=("A", "B"), n_frames=60, fps=30):
    # 각 프레임 밝기가 프레임 번호와 같은 작은 영상 + json 라벨
    for spk in speakers:
        for ang in angles:
            stem = f"lip_J_1_F_02_{spk}_{ang}_001"
            vdir = root / "원천데이터" / "TS1" / "소음환경1" / spk
            ldir = root / "라벨링데이터" / "TL1" / "소음환경1" / spk
            vdir.mkdir(parents=True, exist_ok=True)
            ldir.mkdir(parents=True, exist_ok=True)
            vw = cv2.VideoWriter(str(vdir / f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
            for i in range(n_frames):
                vw.write(np.full((48, 64, 3), i * 4, np.uint8))
            vw.release()
            # 실제 AI Hub 처럼 [y위, x왼쪽, y아래, x오른쪽] 순서 (x 40~62, y 2~20 영역)
            # bbox 리스트가 영상보다 조금 김 (실제 데이터와 같은 상황)
            lip = [[2, 40, 20, 62]] * (n_frames + 5)
            label = [{
                "Video_info": {"video_Name": f"{stem}.mp4", "FPS": fps, "Resolution": "64*48"},
                "Video_env": {"env": "x", "Angle": ang},
                "Sentence_info": [
                    {"ID": 1, "topic": "t", "sentence_text": "안녕하세요", "start_time": 0.1, "end_time": 0.9},
                    {"ID": 2, "topic": "t", "sentence_text": "끝부분", "start_time": 1.5, "end_time": 2.2},
                ],
                "speaker_info": {"speaker_ID": spk, "Specificity": "C", "Gender": "F", "Age": 2},
                "Bounding_box_info": {"Face_bounding_box": {"xtl_ytl_xbr_ybr": lip},
                                      "Lip_bounding_box": {"xtl_ytl_xbr_ybr": lip}},
            }]
            (ldir / f"{stem}.json").write_text(json.dumps(label, ensure_ascii=False), encoding="utf-8")


def test_find_and_select_pairs(tmp_path):
    _fake_dataset(tmp_path, n_frames=5)
    pairs, stats = find_pairs(tmp_path / "원천데이터", tmp_path / "라벨링데이터")
    assert stats["pairs"] == 4 and stats["video_only"] == 0
    assert {p.speaker_id for p in select_pairs(pairs, ["A"])} == {"C001", "C002"}
    assert len(select_pairs(pairs, None, max_videos_per_speaker=1)) == 2


def test_run_end_to_end_and_resume(tmp_path):
    _fake_dataset(tmp_path)
    out = tmp_path / "processed"
    res = run(tmp_path / "원천데이터", tmp_path / "라벨링데이터", out,
              num_frames=16, size=24, angles=["A"], preview=True, log=lambda _: None)
    assert res == {"processed": 2, "failed": 0, "sentences": 4, "total": 4}

    with open(out / "manifest.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert {r["speaker_id"] for r in rows} == {"C001", "C002"}
    assert {r["angle"] for r in rows} == {"A"}
    arr = np.load(out / rows[0]["npy"])
    assert arr.shape == (16, 24, 24) and arr.dtype == np.uint8   # 흑백 (팀 roi 와 같은 형식)
    # 첫 문장 0.1~0.9초 = 3~26번 프레임. 밝기 = 번호 x 4 로 만들었으니 정확한 프레임을 읽었는지 확인
    idx = [int(i) for i in rows[0]["frame_indices"].split()]
    assert idx[0] == 3 and idx[-1] == 26
    assert np.allclose(arr.reshape(16, -1).mean(1), np.array(idx) * 4, atol=6)
    # 두 번째 문장(1.5~2.2초 = 45~65번)은 영상(60프레임) 끝을 넘어도 마지막 프레임으로 채워짐
    s2 = next(r for r in rows if r["sentence_id"] == "2")
    assert np.load(out / s2["npy"]).shape == (16, 24, 24)
    assert len(list((out / "preview").glob("*.jpg"))) == 2

    again = run(tmp_path / "원천데이터", tmp_path / "라벨링데이터", out,
                num_frames=16, size=24, angles=["A"], log=lambda _: None)
    assert again["processed"] == 0 and again["total"] == 4   # 이어하기: 다시 처리하지 않음


def test_wrong_box_order_is_reported_not_saved(tmp_path):
    _fake_dataset(tmp_path)
    out = tmp_path / "processed"
    res = run(tmp_path / "원천데이터", tmp_path / "라벨링데이터", out, angles=["A"],
              box_order="xyxy", log=lambda _: None)   # 순서를 잘못 주면 박스 중심이 화면(48) 밖
    assert res["failed"] == 2 and res["total"] == 0
    assert (out / "errors.csv").exists() and not list(out.rglob("*.npy"))


def test_run_video_mode_parallel(tmp_path):
    _fake_dataset(tmp_path)
    out = tmp_path / "processed"
    res = run(tmp_path / "원천데이터", tmp_path / "라벨링데이터", out,
              num_frames=8, size=16, save_mode="video", workers=2, log=lambda _: None)
    assert res["processed"] == 4 and res["total"] == 8
    with open(out / "manifest.csv", encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert np.load(out / row["npy"]).shape == (2, 8, 16, 16) and row["index"] in ("0", "1")


def test_run_rgb_option(tmp_path):
    _fake_dataset(tmp_path)
    out = tmp_path / "processed"
    run(tmp_path / "원천데이터", tmp_path / "라벨링데이터", out, num_frames=4, size=16,
        angles=["A"], color="rgb", preview=True, log=lambda _: None)
    with open(out / "manifest.csv", encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    assert np.load(out / row["npy"]).shape == (4, 16, 16, 3)
