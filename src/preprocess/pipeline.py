"""전처리 파이프라인: 프레임 단위(FrameResult) / 영상 단위(Utterance).

학습(OLKAVS, 자체 수집)과 실시간 인증이 모두 이 코드를 거쳐야
입술 ROI 가 같은 방식으로 잘린다. 다른 곳에서 따로 구현하지 말 것.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.common.types import TARGET_FPS, FrameResult, Utterance
from src.preprocess import geometry as G
from src.preprocess.landmarker import DEFAULT_MODEL_PATH, FaceLandmarker

NUM_LIP_POINTS = len(G.LIP_IDX)


def process_frame(frame_bgr: np.ndarray, timestamp: float,
                  landmarker: FaceLandmarker) -> FrameResult:
    """프레임 1장을 전처리한다. timestamp 단위는 초."""
    lm, matrix = landmarker.detect(frame_bgr, int(round(timestamp * 1000)))
    if lm is None:
        return FrameResult(face_found=False, timestamp=timestamp)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    kps5 = G.get_kps5(lm)
    aligned = G.align_face(frame_bgr, kps5)
    x1, y1 = lm.min(axis=0)
    x2, y2 = lm.max(axis=0)
    return FrameResult(
        face_found=True,
        timestamp=timestamp,
        bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
        landmarks=lm,
        kps5=kps5,
        yaw=G.yaw_from_matrix(matrix),
        sharpness=G.sharpness(aligned) if aligned is not None else None,
        aligned_face=aligned,
        lip_roi=G.crop_lip_roi(gray, lm),
        lip_lm=G.normalize_lip_landmarks(lm),
    )


def select_quality_frames(results: list[FrameResult], k: int = 5,
                          max_abs_yaw: float = 20.0,
                          min_sharpness: float = 100.0) -> list[FrameResult]:
    """얼굴 인식용 품질 프레임을 선명도 순으로 최대 k장 고른다. 기준 미달이면 빈 리스트일 수 있다."""
    ok = [
        r for r in results
        if r.face_found and r.aligned_face is not None
        and (r.yaw is None or abs(r.yaw) <= max_abs_yaw)
        and (r.sharpness or 0.0) >= min_sharpness
    ]
    ok.sort(key=lambda r: r.sharpness or 0.0, reverse=True)
    return ok[:k]


def _forward_fill(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """valid=False 프레임을 직전 유효 프레임으로 채운다. 앞쪽 무효 구간은 첫 유효 프레임으로."""
    if not valid.any():
        return arr
    out = arr.copy()
    idx = np.where(valid, np.arange(len(valid)), -1)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(valid))
    idx[idx < 0] = first
    return out[idx]


def frames_to_utterance(results: list[FrameResult], utt_type: str, label: str,
                        speaker_id: str, meta: dict | None = None) -> Utterance:
    """25 fps 로 맞춰진 FrameResult 리스트 → Utterance. 실시간 데모에서도 사용."""
    T = len(results)
    roi = np.zeros((T, G.ROI_SIZE, G.ROI_SIZE), dtype=np.uint8)
    lip_lm = np.zeros((T, NUM_LIP_POINTS, 2), dtype=np.float32)
    valid = np.zeros(T, dtype=bool)
    for i, r in enumerate(results):
        if r.face_found and r.lip_roi is not None:
            roi[i], lip_lm[i], valid[i] = r.lip_roi, r.lip_lm, True
    return Utterance(
        roi=_forward_fill(roi, valid),
        lip_lm=_forward_fill(lip_lm, valid),
        valid=valid,
        utt_type=utt_type,
        label=label,
        speaker_id=speaker_id,
        fps=TARGET_FPS,
        meta=dict(meta or {}),
    )


def _target_source_indices(n_src: int, src_fps: float, target_fps: float = TARGET_FPS) -> list[int]:
    """원본 프레임 인덱스 중 target_fps 시점에 가장 가까운 것들 (nearest 리샘플링)."""
    duration = n_src / src_fps
    n_tgt = int(np.floor(duration * target_fps + 1e-6))
    return [min(int(round(k / target_fps * src_fps)), n_src - 1) for k in range(n_tgt)]


def process_video(path: str | Path, utt_type: str, label: str, speaker_id: str,
                  meta: dict | None = None,
                  model_path: str | Path = DEFAULT_MODEL_PATH) -> Utterance:
    """영상 파일 → 25 fps Utterance. OLKAVS, 자체 수집 데이터 모두 이 함수를 쓴다."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    picks = _target_source_indices(len(frames), src_fps)
    cache: dict[int, FrameResult] = {}
    results: list[FrameResult] = []
    with FaceLandmarker(model_path, video_mode=True) as lmk:
        for k, src_idx in enumerate(picks):
            if src_idx not in cache:
                cache[src_idx] = process_frame(frames[src_idx], k / TARGET_FPS, lmk)
            results.append(cache[src_idx])

    meta = dict(meta or {})
    meta.update(source=str(path), source_fps=float(src_fps), source_frames=len(frames))
    return frames_to_utterance(results, utt_type, label, speaker_id, meta)
