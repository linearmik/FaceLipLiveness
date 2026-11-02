from __future__ import annotations

import cv2
import numpy as np

# MediaPipe FACE_LANDMARKS_LIPS 고유 인덱스 40개
LIP_IDX = np.array([
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
    178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317,
    318, 321, 324, 375, 402, 405, 409, 415,
])
IDX_MOUTH_CORNERS = (61, 291)
IDX_EYE_OUTER = (33, 263)
IDX_IRIS = (468, 473)
IDX_NOSE_TIP = 1

# InsightFace 112x112 정렬 템플릿
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

ROI_SIZE = 96
ROI_SCALE = 0.8  # ROI 한 변 = 눈 바깥끝 거리 * 0.8


def _sort_by_x(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (a, b) if a[0] <= b[0] else (b, a)


def get_kps5(lm: np.ndarray) -> np.ndarray:
    eye_l, eye_r = _sort_by_x(lm[IDX_IRIS[0]], lm[IDX_IRIS[1]])
    mouth_l, mouth_r = _sort_by_x(lm[IDX_MOUTH_CORNERS[0]], lm[IDX_MOUTH_CORNERS[1]])
    return np.stack([eye_l, eye_r, lm[IDX_NOSE_TIP], mouth_l, mouth_r]).astype(np.float32)


def align_face(img_bgr: np.ndarray, kps5: np.ndarray, size: int = 112) -> np.ndarray | None:
    dst = ARCFACE_DST * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(kps5.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img_bgr, M, (size, size), borderValue=0)


def mouth_frame(lm: np.ndarray) -> tuple[np.ndarray, float, float]:
    center = (lm[IDX_MOUTH_CORNERS[0]] + lm[IDX_MOUTH_CORNERS[1]]) / 2.0
    eye_l, eye_r = _sort_by_x(lm[IDX_EYE_OUTER[0]], lm[IDX_EYE_OUTER[1]])
    d = eye_r - eye_l
    return center.astype(np.float32), float(np.hypot(d[0], d[1])), float(np.arctan2(d[1], d[0]))


def crop_lip_roi(gray: np.ndarray, lm: np.ndarray, size: int = ROI_SIZE,
                 scale: float = ROI_SCALE) -> np.ndarray:
    center, eye_dist, angle = mouth_frame(lm)
    side = max(eye_dist * scale, 1e-6)
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])),
                                float(np.degrees(angle)), size / side)
    M[:, 2] += size / 2.0 - center
    return cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def normalize_lip_landmarks(lm: np.ndarray) -> np.ndarray:
    # 입 중심 원점, 눈선 수평, 눈 거리 1
    center, eye_dist, angle = mouth_frame(lm)
    pts = lm[LIP_IDX].astype(np.float64) - center
    c, s = np.cos(angle), np.sin(angle)
    pts = pts @ np.array([[c, s], [-s, c]]).T / max(eye_dist, 1e-6)
    return pts.astype(np.float32)


def yaw_from_matrix(matrix: np.ndarray | None) -> float | None:
    if matrix is None:
        return None
    R = np.asarray(matrix, dtype=np.float64)[:3, :3]
    return float(np.degrees(np.arctan2(R[0, 2], R[2, 2])))


def face_sharpness(aligned: np.ndarray) -> float:
    # 머리카락 영향을 빼려고 눈~입 영역만 사용
    gray = aligned if aligned.ndim == 2 else cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    center = gray[int(h * 0.36):int(h * 0.89), int(w * 0.25):int(w * 0.75)]
    return float(cv2.Laplacian(center, cv2.CV_64F).var())
