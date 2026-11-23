# 사용자 등록: 숫자 녹화 영상으로 얼굴 템플릿 + 숫자별 입술 템플릿 생성 (여러 세션을 주면 여러 날 등록)
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.auth import Authenticator  # noqa: E402
from src.preprocess import load_utterance, process_video_full, select_quality_frames  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--sessions", default="", help="쉼표 구분, 비우면 전체 세션 (예: 20261113_s1,20261123_s1)")
    ap.add_argument("--per-digit", type=int, default=3, help="세션마다 숫자당 등록 발화 수")
    ap.add_argument("--face-videos", type=int, default=6, help="얼굴 템플릿에 쓸 영상 수")
    ap.add_argument("--processed", default=str(ROOT / "data/processed"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--min-valid", type=float, default=0.8)
    args = ap.parse_args()

    user_dir = Path(args.processed) / args.user
    sessions = args.sessions.split(",") if args.sessions else sorted(p.name for p in user_dir.iterdir() if p.is_dir())
    digit_utts: dict[int, list] = defaultdict(list)
    for sess in sessions:
        per: dict[int, list] = defaultdict(list)
        for p in sorted((user_dir / sess).glob("digit_*.npz")):
            u = load_utterance(p)
            if u.is_usable(args.min_valid) and u.label.isdigit() and len(per[int(u.label)]) < args.per_digit:
                per[int(u.label)].append(u)
        for d, us in per.items():
            digit_utts[d] += us
    missing = [d for d in range(10) if len(digit_utts[d]) < 2]
    if missing:
        sys.exit(f"숫자 {missing} 의 등록 발화가 2개 미만입니다 ({user_dir}, 세션 {sessions}).")

    videos = [v for s in sessions for v in sorted((Path(args.raw) / args.user / s).glob("digit_*.mp4"))]
    step = max(1, len(videos) // max(1, args.face_videos))
    faces = []
    lmk = FaceLandmarker(video_mode=True)
    try:
        for v in videos[::step][:args.face_videos]:
            _, frames = process_video_full(v, "digit", "", args.user, landmarker=lmk)
            faces += [r.aligned_face for r in select_quality_frames(frames, 2)]
    finally:
        lmk.close()
    if not faces:
        sys.exit(f"얼굴 프레임을 찾지 못했습니다: {Path(args.raw) / args.user}")

    auth = Authenticator()
    auth.enroll(args.user, digit_utts, faces)
    print(f"{args.user} 등록 완료: 세션 {', '.join(sessions)}, 숫자당 입술 템플릿 "
          f"{min(map(len, digit_utts.values()))}~{max(map(len, digit_utts.values()))}개, 얼굴 프레임 {len(faces)}장")
    print(f"입술 템플릿: {auth.templates_path}  (방법: {auth.lip.method})")


if __name__ == "__main__":
    main()
