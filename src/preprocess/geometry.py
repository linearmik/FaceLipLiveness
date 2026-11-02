"""랜드마크 기반 기하 연산: 5점 추출, 얼굴 정렬, 입술 ROI, 입술 좌표 정규화.

MediaPipe 에 의존하지 않는 순수 numpy/OpenCV 코드라서 단위 테스트가 쉽다.
"""
from __future__ import annotations

import cv2
import numpy as np

# MediaPipe Face Landmarker (478점) 인덱스
LIP_IDX = np.array([
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
    178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317,
    318, 321, 324, 375, 402, 405, 409, 415,
])  # FACE_LANDMARKS_LIPS 의 고유 인덱스 40개, 오름차순
IDX_MOUTH_CORNERS = (61, 291)
IDX_EYE_OUTER = (33, 263)
IDX_IRIS = (468, 473)
IDX_NOSE_TIP = 1

# InsightFace(ArcFace) 112x112 정렬 템플릿: 왼눈, 오른눈, 코, 왼입꼬리, 오른입꼬리
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

ROI_SIZE = 96
ROI_SCALE = 0.8  # 입술 ROI 한 변 = 눈 바깥끝 거리 * ROI_SCALE


def _sort_by_x(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """이미지 기준 왼쪽 점이 먼저 오도록 정렬 (MediaPipe 좌우 정의와 무관하게 동작)."""
    return (a, b) if a[0] <= b[0] else (b, a)


def get_kps5(lm: np.ndarray) -> np.ndarray:
    """478점 랜드마크에서 ArcFace 정렬용 5점을 뽑는다. 반환 (5, 2) float32."""
    eye_l, eye_r = _sort_by_x(lm[IDX_IRIS[0]], lm[IDX_IRIS[1]])
    mouth_l, mouth_r = _sort_by_x(lm[IDX_MOUTH_CORNERS[0]], lm[IDX_MOUTH_CORNERS[1]])
    return np.stack([eye_l, eye_r, lm[IDX_NOSE_TIP], mouth_l, mouth_r]).astype(np.float32)


def align_face(img_bgr: np.ndarray, kps5: np.ndarray, size: int = 112) -> np.ndarray | None:
    """5점 유사 변환으로 ArcFace 입력용 얼굴을 정렬한다 (insightface norm_crop 과 같은 방식)."""
    dst = ARCFACE_DST * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(kps5.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img_bgr, M, (size, size), borderValue=0)


def mouth_frame(lm: np.ndarray) -> tuple[np.ndarray, float, float]:
    """입 중심, 눈 바깥끝 거리, 눈선 기울기(라디안)를 반환한다."""
    center = (lm[IDX_MOUTH_CORNERS[0]] + lm[IDX_MOUTH_CORNERS[1]]) / 2.0
    eye_l, eye_r = _sort_by_x(lm[IDX_EYE_OUTER[0]], lm[IDX_EYE_OUTER[1]])
    d = eye_r - eye_l
    eye_dist = float(np.hypot(d[0], d[1]))
    angle = float(np.arctan2(d[1], d[0]))
    return center.astype(np.float32), eye_dist, angle


def crop_lip_roi(gray: np.ndarray, lm: np.ndarray, size: int = ROI_SIZE,
                 scale: float = ROI_SCALE) -> np.ndarray:
    """눈선이 수평이 되도록 회전하고, 입 중심 기준 정사각형을 size x size 로 자른다."""
    center, eye_dist, angle = mouth_frame(lm)
    side = max(eye_dist * scale, 1e-6)
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])),
                                float(np.degrees(angle)), size / side)
    M[:, 2] += size / 2.0 - center
    return cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def normalize_lip_landmarks(lm: np.ndarray) -> np.ndarray:
    """입술 40점을 (입 중심 원점, 눈선 수평, 눈 거리 1) 좌표계로 바꾼다. 반환 (40, 2) float32."""
    center, eye_dist, angle = mouth_frame(lm)
    pts = lm[LIP_IDX].astype(np.float64) - center
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s], [-s, c]])  # -angle 회전
    pts = pts @ rot.T / max(eye_dist, 1e-6)
    return pts.astype(np.float32)


def yaw_from_matrix(matrix: np.ndarray | None) -> float | None:
    """MediaPipe facial transformation matrix (4x4)에서 좌우 회전(yaw, 도)을 근사한다."""
    if matrix is None:
        return None
    R = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))


def sharpness(img: np.ndarray) -> float:
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
