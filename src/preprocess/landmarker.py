"""MediaPipe Face Landmarker (Tasks API) 래퍼."""
from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")


class FaceLandmarker:
    """프레임 1장 → (478, 2) 픽셀 좌표 랜드마크 + 4x4 변환 행렬.

    video_mode=True 이면 detect() 의 timestamp_ms 가 반드시 증가해야 한다.
    영상 파일 하나마다 새 인스턴스를 만들어 쓴다.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, video_mode: bool = True):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} 가 없습니다. 먼저 `python scripts/download_models.py` 를 실행하세요."
            )
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._video_mode = video_mode
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int = 0
               ) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video_mode:
            result = self._landmarker.detect_for_video(image, int(timestamp_ms))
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
