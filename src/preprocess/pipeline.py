# 학습과 실시간 인증 모두 이 코드로 전처리할 것 (따로 구현하면 ROI가 어긋남)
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
        sharpness=G.face_sharpness(aligned) if aligned is not None else None,
        aligned_face=aligned,
        lip_roi=G.crop_lip_roi(gray, lm),
        lip_lm=G.normalize_lip_landmarks(lm),
    )


def select_quality_frames(results: list[FrameResult], k: int = 5,
                          max_abs_yaw: float = 20.0,
                          min_sharpness: float = 20.0) -> list[FrameResult]:
    # 절대 기준은 낮게 두고, 통과한 프레임 중 선명도 상위 k장
    ok = [
        r for r in results
        if r.face_found and r.aligned_face is not None
        and (r.yaw is None or abs(r.yaw) <= max_abs_yaw)
        and (r.sharpness or 0.0) >= min_sharpness
    ]
    ok.sort(key=lambda r: r.sharpness or 0.0, reverse=True)
    return ok[:k]


def _forward_fill(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return arr
    idx = np.where(valid, np.arange(len(valid)), -1)
    np.maximum.accumulate(idx, out=idx)
    idx[idx < 0] = int(np.argmax(valid))
    return arr[idx]


def frames_to_utterance(results: list[FrameResult], utt_type: str, label: str,
                        speaker_id: str, meta: dict | None = None) -> Utterance:
    # results 는 이미 25fps 여야 함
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
    n_tgt = int(np.floor(n_src / src_fps * target_fps + 1e-6))
    return [min(int(round(k / target_fps * src_fps)), n_src - 1) for k in range(n_tgt)]


def process_video(path: str | Path, utt_type: str, label: str, speaker_id: str,
                  meta: dict | None = None,
                  model_path: str | Path = DEFAULT_MODEL_PATH,
                  landmarker: FaceLandmarker | None = None) -> Utterance:
    # 영상을 많이 처리할 때는 landmarker 를 한 번 만들어 넘기면 빠르고 안정적
    return process_video_full(path, utt_type, label, speaker_id, meta, model_path, landmarker)[0]


def process_video_full(path: str | Path, utt_type: str, label: str, speaker_id: str,
                       meta: dict | None = None,
                       model_path: str | Path = DEFAULT_MODEL_PATH,
                       landmarker: FaceLandmarker | None = None,
                       sync_crops: bool = False) -> tuple[Utterance, list[FrameResult]]:
    # 인증용: 발화와 함께 프레임별 결과(정렬된 얼굴 포함)도 돌려줌. sync_crops 면 SyncNet 용 얼굴 224x224 도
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
    lmk = landmarker or FaceLandmarker(model_path, video_mode=True)
    try:
        for k, src_idx in enumerate(picks):
            if src_idx not in cache:
                cache[src_idx] = process_frame(frames[src_idx], k / TARGET_FPS, lmk)
                if sync_crops and cache[src_idx].face_found:
                    from src.voice.syncnet import face_crop
                    cache[src_idx].sync_crop = face_crop(frames[src_idx], cache[src_idx].bbox)
            results.append(cache[src_idx])
    finally:
        if landmarker is None:
            lmk.close()

    meta = dict(meta or {})
    meta.update(source=str(path), source_fps=float(src_fps), source_frames=len(frames))
    return frames_to_utterance(results, utt_type, label, speaker_id, meta), results
