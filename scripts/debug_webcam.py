# 전처리 결과 확인용 (q 종료), 숫자 0~4는 정렬용 5점
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import process_frame  # noqa: E402
from src.preprocess.geometry import LIP_IDX  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402


def main(cam: int = 0) -> None:
    cap = cv2.VideoCapture(cam)
    t0 = time.time()
    last = -1.0
    with FaceLandmarker(ROOT / "models/face_landmarker.task", video_mode=True) as lmk:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = max(time.time() - t0, last + 1e-3)
            last = t
            tic = time.perf_counter()
            r = process_frame(frame, t, lmk)
            ms = (time.perf_counter() - tic) * 1000

            vis = frame.copy()
            if r.face_found:
                for x, y in r.landmarks[LIP_IDX]:
                    cv2.circle(vis, (int(x), int(y)), 1, (0, 255, 0), -1)
                for i, (x, y) in enumerate(r.kps5):
                    cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
                    cv2.putText(vis, str(i), (int(x) + 4, int(y) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                info = f"yaw {r.yaw:+.1f}  sharp {r.sharpness:.0f}  {ms:.0f} ms"
                side = np.zeros((112 + 96, 112, 3), np.uint8)
                side[:112] = r.aligned_face
                side[112:, :96] = cv2.cvtColor(r.lip_roi, cv2.COLOR_GRAY2BGR)
                cv2.imshow("aligned / lip roi", side)
            else:
                info = f"no face  {ms:.0f} ms"
            cv2.putText(vis, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("debug", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
