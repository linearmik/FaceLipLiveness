from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")


class FaceLandmarker:
    # video_mode 는 timestamp 가 계속 증가해야 해서, 영상이 바뀌어 시간이 되돌아가면 내부에서 이어 붙임
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, video_mode: bool = True):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} 가 없습니다. 먼저 `python scripts/download_models.py` 를 실행하세요."
            )
        options = vision.FaceLandmarkerOptions(
            # 경로 대신 바이트로 넘긴다: MediaPipe 는 한글 등 비ASCII 경로(Windows 사용자 폴더)를 열지 못한다
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._video_mode = video_mode
        self._offset = 0
        self._last_ts = -1
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int = 0
               ) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video_mode:
            ts = int(timestamp_ms) + self._offset
            if ts <= self._last_ts:
                self._offset += self._last_ts - ts + 1
                ts = self._last_ts + 1
            self._last_ts = ts
            result = self._landmarker.detect_for_video(image, ts)
        else:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None, None
        lm = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float32)
        matrix = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float32)
        return lm, matrix

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
