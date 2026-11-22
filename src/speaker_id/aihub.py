# AI Hub 한국어 립리딩 데이터 -> 화자 ID 분류(CNN+GRU) 학습용 입력 만들기
#
# 영상 1개를 처리하는 흐름
#   1) 영상(.mp4)과 라벨(.json)을 파일명(확장자 뺀 이름)으로 짝짓기
#   2) json 의 문장 구간(초 단위) -> 프레임 번호 범위로 바꾸고, 그 안에서 16개를 균등 간격으로 고르기
#   3) 영상을 처음부터 순서대로 한 번만 읽으면서, 고른 프레임에서만 입술 박스를 잘라 96x96 흑백으로 줄이기
#   4) 문장마다 (16, 96, 96) 배열을 .npy 로 저장하고, 화자 ID·문장 정보는 매니페스트(csv)에 기록
#
# 결과인 흑백 96x96 입술 사진(npz 의 roi)이다. 학습 입력과 실제 입력의 형식이 같아야 모델이 동작한다.
# (color="rgb" 로 주면 (16, 96, 96, 3) 컬러로 저장 -> 비교 실험용)
#
#   - 프레임 번호(인덱스): 0부터 세는 사진 번호. t초 지점의 프레임 번호 ≈ t × fps.
#   - 이미지 배열: OpenCV 는 사진을 (세로 픽셀, 가로 픽셀, 색 채널 3개) 모양의 숫자 배열로 다룬다.
#     각 숫자는 0~255 밝기값(uint8). 흑백으로 바꾸면 채널이 없어져 (세로, 가로) 가 된다.
#     (컬러로 저장할 때는 OpenCV 의 B,G,R 색 순서를 R,G,B 로 바꾼다.)
#   - bbox(바운딩 박스): 사진 안의 사각형. 코드 안에서는 항상 [왼쪽 x, 위 y, 오른쪽 x, 아래 y] 로 다룬다.
#     사진 좌표는 왼쪽 위가 (0, 0) 이고 x 는 오른쪽, y 는 아래로 갈수록 커진다.
#
# 주의: AI Hub json 의 키 이름은 "xtl_ytl_xbr_ybr" 이지만 실제 값은 [y위, x왼쪽, y아래, x오른쪽] 순서다.
#       (테스트 데이터 프레임에 박스를 그려 확인함. 그대로 쓰면 입술 대신 옷이 잘린다.)
#       그래서 기본값 box_order="yxyx" 로 읽을 때 순서를 바꾼다. 다른 묶음에서 다르면 설정만 "xyxy" 로.
from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

MANIFEST_FIELDS = [
    "npy",             # out 폴더 기준 상대 경로
    "index",           # save_mode=video 일 때 npy 안에서 몇 번째 문장인지 (sentence 모드는 -1 = 파일 전체)
    "speaker_id",      # 학습 라벨
    "video", "sentence_id", "topic", "sentence_text", "start_time", "end_time",
    "angle", "gender", "age", "specificity",
    "frame_indices",   # 실제로 뽑은 프레임 번호 16개 (디버깅용)
]
PARTS_DIR = "_parts"   # 영상별 결과 기록. 이 파일이 있으면 "처리 완료"로 보고 다음 실행 때 건너뜀


# ---------------------------------------------------------------- 라벨(json) 읽기

@dataclass
class Sentence:
    id: int
    topic: str
    text: str
    start: float   # 초
    end: float     # 초


@dataclass
class VideoLabel:
    stem: str
    speaker_id: str
    angle: str
    fps: float
    gender: str
    age: str
    specificity: str
    sentences: list[Sentence]
    lip_boxes: np.ndarray   # (프레임 수, 4) float32, 잘못된 박스는 NaN


def _to_boxes(rows: list) -> np.ndarray:
    # 프레임별 [xtl, ytl, xbr, ybr] 리스트 -> (N, 4) 배열
    # 비어 있거나 크기가 0 이하인 박스는 NaN 으로 표시해 두고, 쓸 때 가까운 정상 박스로 대체한다
    out = np.full((len(rows), 4), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        if isinstance(r, (list, tuple)) and len(r) == 4 and all(isinstance(v, (int, float)) for v in r):
            if r[2] > r[0] and r[3] > r[1]:
                out[i] = r
    return out


def load_label(json_path: str | Path, box_order: str = "yxyx") -> VideoLabel:
    # json 최상위는 원소 1개짜리 리스트 -> 그 안의 dict 를 꺼내 필요한 값만 정리
    if box_order not in ("yxyx", "xyxy"):
        raise ValueError(f"box_order 는 yxyx 또는 xyxy: {box_order}")
    with open(json_path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    d = raw[0] if isinstance(raw, list) else raw
    vi, env, spk = d["Video_info"], d.get("Video_env", {}), d["speaker_info"]
    sentences = [
        Sentence(int(s["ID"]), str(s.get("topic", "")), str(s.get("sentence_text", "")),
                 float(s["start_time"]), float(s["end_time"]))
        for s in d["Sentence_info"]
    ]
    boxes = _to_boxes(d["Bounding_box_info"]["Lip_bounding_box"]["xtl_ytl_xbr_ybr"])
    if box_order == "yxyx":   # [y위, x왼쪽, y아래, x오른쪽] -> [x왼쪽, y위, x오른쪽, y아래]
        boxes = boxes[:, [1, 0, 3, 2]]
    return VideoLabel(
        stem=Path(json_path).stem,
        speaker_id=str(spk["speaker_ID"]),
        angle=str(env.get("Angle", "")),
        fps=float(vi["FPS"]),
        gender=str(spk.get("Gender", "")),
        age=str(spk.get("Age", "")),
        specificity=str(spk.get("Specificity", "")),
        sentences=sentences,
        lip_boxes=boxes,
    )


def parse_stem(stem: str) -> tuple[str, str] | None:
    # 파일명에서 (화자, 각도) 를 바로 읽기. 예: lip_J_1_F_02_C032_A_010 -> ("C032", "A")
    # json 을 열지 않아도 돼서 수만 개 파일을 고르는 단계가 빠르다 (규칙이 다르면 None)
    p = stem.split("_")
    if len(p) == 8 and p[0] == "lip":
        return p[5], p[6]
    return None


# ---------------------------------------------------------------- 영상-라벨 짝짓기

@dataclass
class Pair:
    stem: str
    video: Path
    label: Path
    speaker_id: str
    angle: str


def _index(root: Path, ext: str) -> dict[str, Path]:
    # root 아래 모든 하위 폴더에서 확장자가 ext 인 파일을 {파일명: 경로} 로 모음
    out: dict[str, Path] = {}
    for p in sorted(root.rglob(f"*{ext}")):
        out.setdefault(p.stem, p)   # 같은 이름이 두 번 나오면 첫 번째만 사용
    return out


def find_pairs(videos_root: str | Path, labels_root: str | Path) -> tuple[list[Pair], dict]:
    # 영상 폴더(TS1...)와 라벨 폴더(TL1...)는 상위 이름만 달라서, 경로 대신 파일명으로 짝을 맞춘다
    videos = _index(Path(videos_root), ".mp4")
    labels = _index(Path(labels_root), ".json")
    pairs = []
    for stem in sorted(videos.keys() & labels.keys()):
        info = parse_stem(stem)
        if info is None:   # 파일명 규칙이 다르면 json 에서 직접 읽음 (느리지만 안전)
            lb = load_label(labels[stem])
            info = (lb.speaker_id, lb.angle)
        pairs.append(Pair(stem, videos[stem], labels[stem], *info))
    stats = {"videos": len(videos), "labels": len(labels), "pairs": len(pairs),
             "video_only": len(videos.keys() - labels.keys()), "label_only": len(labels.keys() - videos.keys())}
    return pairs, stats


def select_pairs(pairs: list[Pair], angles: list[str] | None = None,
                 max_videos_per_speaker: int = 0, limit: int = 0) -> list[Pair]:
    # 각도 필터 -> 화자당 최대 영상 수 -> 전체 개수 제한 (항상 파일명 순이라 몇 번 돌려도 같은 결과)
    if angles:
        pairs = [p for p in pairs if p.angle in angles]
    if max_videos_per_speaker > 0:
        seen: Counter = Counter()
        kept = []
        for p in pairs:
            if seen[p.speaker_id] < max_videos_per_speaker:
                seen[p.speaker_id] += 1
                kept.append(p)
        pairs = kept
    return pairs[:limit] if limit > 0 else pairs


# ---------------------------------------------------------------- 프레임 고르기 / 자르기

def sample_indices(start_s: float, end_s: float, fps: float, num_frames: int, n_frames: int) -> np.ndarray:
    # 문장 구간 [start_s, end_s] 에서 프레임 번호 num_frames 개를 균등 간격으로 고른다
    # 1) 초 -> 프레임 번호. end 는 "말이 끝난 순간"이라 그 직전 프레임까지 사용
    first = int(round(start_s * fps))
    last = max(int(round(end_s * fps)) - 1, first)
    # 2) first~last 를 같은 간격으로 num_frames 개 (구간이 짧으면 같은 번호가 반복됨 -> 길이는 항상 동일)
    idx = np.linspace(first, last, num_frames).round().astype(int)
    # 3) bbox 리스트 길이를 넘어가면 가장 가까운 유효 번호(0 또는 마지막)로 보정
    return np.clip(idx, 0, n_frames - 1)


def box_at(boxes: np.ndarray, i: int) -> np.ndarray:
    # i 번째 프레임의 입술 박스. 그 프레임 박스가 없으면 시간상 가장 가까운 정상 박스를 사용
    i = int(np.clip(i, 0, len(boxes) - 1))
    if not np.isnan(boxes[i, 0]):
        return boxes[i]
    valid = np.flatnonzero(~np.isnan(boxes[:, 0]))
    if valid.size == 0:
        raise ValueError("정상적인 입술 박스가 하나도 없음")
    return boxes[valid[np.abs(valid - i).argmin()]]


def crop_resize(frame: np.ndarray, box: np.ndarray, size: int, color: str = "gray") -> np.ndarray:
    # 프레임(사진)에서 박스 영역만 잘라 size x size 로 줄이고 흑백 (size, size) 또는 RGB (size, size, 3) 로 바꿈
    if color not in ("gray", "rgb"):
        raise ValueError(f"color 는 gray 또는 rgb: {color}")
    h, w = frame.shape[:2]
    # 박스 중심이 화면 밖이면 좌표 순서(box_order)나 라벨이 잘못된 것 -> 엉뚱한 곳을 자르지 않고 에러로 기록
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if not (0 <= cx < w and 0 <= cy < h):
        raise ValueError(f"입술 박스 중심 ({cx:.0f}, {cy:.0f}) 이 화면({w}x{h}) 밖: box_order 설정을 확인하세요")
    # 박스가 사진 밖으로 나가면 사진 경계 안으로 보정 (최소 1픽셀은 남김)
    x1 = int(np.clip(np.floor(box[0]), 0, w - 1))
    y1 = int(np.clip(np.floor(box[1]), 0, h - 1))
    x2 = int(np.clip(np.ceil(box[2]), x1 + 1, w))
    y2 = int(np.clip(np.ceil(box[3]), y1 + 1, h))
    crop = frame[y1:y2, x1:x2]   # 배열 자르기: [세로 범위, 가로 범위]
    # INTER_AREA: 크게 줄일 때 계단 현상이 적은 축소 방식
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    # 흑백: 팀 전처리(src/preprocess/pipeline.py)와 같은 cv2.COLOR_BGR2GRAY 변환
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY if color == "gray" else cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 영상 읽기

def _open_video(path: Path) -> tuple[cv2.VideoCapture, Path | None]:
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap, None
    # 일부 OpenCV 버전은 Windows 에서 한글 경로를 못 연다 -> 영문 이름 임시 파일로 복사해서 열기
    tmp = Path(tempfile.gettempdir()) / f"aihub_lip_{os.getpid()}{path.suffix}"
    shutil.copyfile(path, tmp)
    cap = cv2.VideoCapture(str(tmp))
    if cap.isOpened():
        return cap, tmp
    tmp.unlink(missing_ok=True)
    raise OSError(f"영상을 열 수 없음: {path}")


def read_crops(video_path: str | Path, boxes: dict[int, np.ndarray], size: int,
               color: str = "gray") -> dict[int, np.ndarray]:
    # 필요한 프레임 번호들({번호: 입술 박스})만 잘라서 {번호: (size, size) 흑백 사진} 으로 돌려줌
    #
    # 영상은 앞에서부터 순서대로 읽는 게 가장 빠르고 정확하다 (중간으로 건너뛰기는 느리고 위치가 틀릴 수 있음).
    #   - grab(): 다음 프레임으로 넘어가기만 함 (사진으로 꺼내지 않아 빠름)
    #   - read(): 다음 프레임을 사진 배열로 꺼냄
    # 1080p 사진을 메모리에 쌓아두면 수 GB 가 되므로, 꺼내는 즉시 잘라서 96x96 만 보관한다.
    cap, tmp = _open_video(Path(video_path))
    crops: dict[int, np.ndarray] = {}
    last_frame = None
    try:
        pos = 0   # 다음에 읽힐 프레임 번호
        for target in sorted(boxes):
            while pos < target and cap.grab():
                pos += 1
            if pos < target:
                break           # 영상이 bbox 리스트보다 일찍 끝남
            ok, frame = cap.read()
            if not ok:
                break
            pos += 1
            crops[target] = crop_resize(frame, boxes[target], size, color)
            last_frame = frame
    finally:
        cap.release()
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    if last_frame is None:
        raise OSError(f"프레임을 하나도 읽지 못함: {video_path}")
    # 영상 실제 길이가 bbox 리스트보다 짧아 못 읽은 번호 -> 마지막으로 읽은 프레임으로 대체
    for t in boxes.keys() - crops.keys():
        crops[t] = crop_resize(last_frame, boxes[t], size, color)
    return crops


# ---------------------------------------------------------------- 저장

def _save_npy(path: Path, arr: np.ndarray) -> None:
    # 임시 파일에 다 쓴 뒤 이름을 바꿈 -> 중간에 끊겨도 반쯤 쓰인 파일이 남지 않음
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않음
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_preview(path: Path, clip: np.ndarray, cols: int = 8) -> None:
    # (16, H, W) 흑백 또는 (16, H, W, 3) 컬러를 한 장짜리 격자 이미지(jpg)로 저장 -> 입술이 제대로 잘렸는지 확인용
    n, h, w = clip.shape[:3]
    rows = -(-n // cols)
    grid = np.zeros((rows * h, cols * w) + clip.shape[3:], dtype=clip.dtype)
    for i, img in enumerate(clip):
        r, k = divmod(i, cols)
        grid[r * h:(r + 1) * h, k * w:(k + 1) * w] = img
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", grid if grid.ndim == 2 else cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(str(path))   # cv2.imwrite 는 한글 경로에서 실패할 수 있어 이 방식 사용


# ---------------------------------------------------------------- 영상 1개 처리

def process_video(pair: Pair, out_dir: str | Path, num_frames: int = 16, size: int = 96,
                  save_mode: str = "sentence", preview: bool = False, box_order: str = "yxyx",
                  color: str = "gray") -> dict:
    # 영상 1개 -> 문장별 (num_frames, size, size) 흑백 배열 저장 + 매니페스트 행 목록 반환
    tic = time.time()
    out_dir = Path(out_dir)
    label = load_label(pair.label, box_order)
    n_boxes = len(label.lip_boxes)

    # 1) 문장마다 뽑을 프레임 번호 정하기
    plan: list[tuple[Sentence, np.ndarray]] = []
    skipped = 0
    for s in label.sentences:
        if not s.end > s.start:   # 끝 시간이 시작보다 빠른 잘못된 라벨은 건너뜀
            skipped += 1
            continue
        plan.append((s, sample_indices(s.start, s.end, label.fps, num_frames, n_boxes)))
    if not plan:
        raise ValueError("사용할 수 있는 문장이 없음")

    # 2) 필요한 프레임 번호 전체(중복 제거)와 각 번호의 입술 박스
    boxes = {int(i): box_at(label.lip_boxes, int(i)) for _, idx in plan for i in idx}

    # 3) 영상을 한 번 훑으며 입술만 잘라 오기
    crops = read_crops(pair.video, boxes, size, color)

    # 4) 문장별로 16장을 쌓아 (16, 96, 96) 배열로 만들기
    clips = [np.stack([crops[int(i)] for i in idx]) for _, idx in plan]

    # 5) 저장 + 매니페스트 행 작성
    base = {"speaker_id": label.speaker_id, "video": pair.video.name, "angle": label.angle,
            "gender": label.gender, "age": label.age, "specificity": label.specificity}
    rows = []
    spk_dir = Path(label.speaker_id)
    if save_mode == "video":   # 영상 1개 = 파일 1개, shape (문장 수, 16, 96, 96)
        rel = spk_dir / f"{pair.stem}.npy"
        _save_npy(out_dir / rel, np.stack(clips))
    for k, ((s, idx), clip) in enumerate(zip(plan, clips)):
        if save_mode == "sentence":   # 문장 1개 = 파일 1개, shape (16, 96, 96)
            rel = spk_dir / f"{pair.stem}_s{s.id:03d}.npy"
            _save_npy(out_dir / rel, clip)
        rows.append({**base, "npy": rel.as_posix(), "index": k if save_mode == "video" else -1,
                     "sentence_id": s.id, "topic": s.topic, "sentence_text": s.text,
                     "start_time": s.start, "end_time": s.end,
                     "frame_indices": " ".join(map(str, idx.tolist()))})
    if preview:
        save_preview(out_dir / "preview" / f"{pair.stem}_s{plan[0][0].id:03d}.jpg", clips[0])

    # 6) 이 영상의 결과 기록을 마지막에 저장 (= 처리 완료 표시)
    _write_csv(out_dir / PARTS_DIR / f"{pair.stem}.csv", rows)
    return {"stem": pair.stem, "sentences": len(rows), "skipped": skipped, "seconds": time.time() - tic}


def _job(pair: Pair, out_dir: str, num_frames: int, size: int, save_mode: str, preview: bool,
         box_order: str, color: str) -> dict:
    # 병렬 처리용 래퍼: 에러가 나도 전체를 멈추지 않고 에러 내용을 돌려줌
    try:
        return process_video(pair, out_dir, num_frames, size, save_mode, preview, box_order, color)
    except Exception as e:  # noqa: BLE001
        return {"stem": pair.stem, "error": f"{type(e).__name__}: {e}", "video": str(pair.video)}


# ---------------------------------------------------------------- 전체 실행

def merge_manifest(out_dir: str | Path) -> int:
    # 영상별 결과(_parts/*.csv)를 manifest.csv 하나로 합침 (이전 실행에서 처리한 것까지 모두 포함)
    out_dir = Path(out_dir)
    rows = [r for p in sorted((out_dir / PARTS_DIR).glob("*.csv")) for r in _read_csv(p)]
    _write_csv(out_dir / "manifest.csv", rows)
    return len(rows)


def run(videos_root: str | Path, labels_root: str | Path, out_dir: str | Path, *,
        num_frames: int = 16, size: int = 96, angles: list[str] | None = None,
        max_videos_per_speaker: int = 0, limit: int = 0, save_mode: str = "sentence",
        workers: int = 1, preview: bool = False, box_order: str = "yxyx", color: str = "gray",
        log: Callable[[str], None] = print) -> dict:
    if save_mode not in ("sentence", "video"):
        raise ValueError(f"save_mode 는 sentence 또는 video: {save_mode}")
    if color not in ("gray", "rgb"):
        raise ValueError(f"color 는 gray 또는 rgb: {color}")
    out_dir = Path(out_dir)

    pairs, stats = find_pairs(videos_root, labels_root)
    log(f"영상 {stats['videos']}개, 라벨 {stats['labels']}개 -> 짝지어진 것 {stats['pairs']}개 "
        f"(영상만 {stats['video_only']}, 라벨만 {stats['label_only']})")
    pairs = select_pairs(pairs, angles, max_videos_per_speaker, limit)
    todo = [p for p in pairs if not (out_dir / PARTS_DIR / f"{p.stem}.csv").exists()]
    log(f"선택 {len(pairs)}개 (화자 {len({p.speaker_id for p in pairs})}명), "
        f"이미 처리됨 {len(pairs) - len(todo)}개, 이번에 처리 {len(todo)}개, workers={workers}")

    errors: list[dict] = []
    done = n_sent = 0
    tic = time.time()

    def report(r: dict) -> None:
        nonlocal done, n_sent
        done += 1
        if "error" in r:
            errors.append(r)
            log(f"[{done}/{len(todo)}] 실패 {r['stem']}: {r['error']}")
            return
        n_sent += r["sentences"]
        # 남은 시간 = 지금까지 영상 1개당 평균 시간 × 남은 영상 수
        eta = (time.time() - tic) / done * (len(todo) - done)
        log(f"[{done}/{len(todo)}] {r['stem']}: 문장 {r['sentences']}개 {r['seconds']:.1f}s "
            f"(남은 시간 약 {eta / 60:.0f}분)")

    args = (str(out_dir), num_frames, size, save_mode, preview, box_order, color)
    if workers <= 1:
        for p in todo:
            report(_job(p, *args))
    else:
        # 영상 여러 개를 동시에 처리 (CPU 코어마다 하나씩)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_job, p, *args) for p in todo]):
                report(fut.result())

    if errors:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "errors.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["stem", "video", "error"])
            w.writeheader()
            w.writerows(errors)
    total = merge_manifest(out_dir) if (out_dir / PARTS_DIR).exists() else 0
    log(f"이번 실행: 영상 {done - len(errors)}개 성공, {len(errors)}개 실패, 문장 {n_sent}개, "
        f"{time.time() - tic:.0f}s")
    log(f"manifest.csv 전체 샘플 {total}개 -> {out_dir / 'manifest.csv'}")
    return {"processed": done - len(errors), "failed": len(errors), "sentences": n_sent, "total": total}


def summarize(videos_root: str | Path, labels_root: str | Path, out_csv: str | Path | None = None,
              log: Callable[[str], None] = print) -> dict:
    # 영상을 읽지 않고 파일명만으로 화자 수 / 각도 분포 / 화자별 영상 수를 집계 (어떤 데이터를 쓸지 정하는 용도)
    pairs, stats = find_pairs(videos_root, labels_root)
    by_spk_angle: dict[tuple[str, str], int] = defaultdict(int)
    for p in pairs:
        by_spk_angle[(p.speaker_id, p.angle)] += 1
    angles = Counter(p.angle for p in pairs)
    per_spk = Counter(p.speaker_id for p in pairs)
    log(f"짝지어진 영상 {stats['pairs']}개 (영상만 {stats['video_only']}, 라벨만 {stats['label_only']})")
    log(f"화자 {len(per_spk)}명, 각도별 영상 수: {dict(sorted(angles.items()))}")
    if per_spk:
        v = sorted(per_spk.values())
        log(f"화자당 영상 수: 최소 {v[0]}, 중간 {v[len(v) // 2]}, 최대 {v[-1]}")
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["speaker_id", "angle", "videos"])
            w.writerows([s, a, n] for (s, a), n in sorted(by_spk_angle.items()))
        log(f"화자x각도 표 -> {out_csv}")
    return {**stats, "speakers": len(per_spk), "angles": dict(angles)}
