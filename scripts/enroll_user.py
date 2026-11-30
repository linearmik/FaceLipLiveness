# 사용자 등록: 단어(예전 숫자) 녹화 영상으로 얼굴 템플릿 + 개인화 템플릿 (목소리 또는 숫자별 입술), 여러 세션을 주면 여러 날 등록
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
from src.voice import clip_audio  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--sessions", default="", help="쉼표 구분, 비우면 전체 세션 (예: 20261113_s1,20261123_s1)")
    ap.add_argument("--per-label", "--per-digit", type=int, default=3, dest="per_label",
                    help="세션마다 단어(숫자)당 등록 발화 수")
    ap.add_argument("--face-videos", type=int, default=6, help="얼굴 템플릿에 쓸 영상 수")
    ap.add_argument("--processed", default=str(ROOT / "data/processed"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--min-valid", type=float, default=0.8)
    args = ap.parse_args()

    user_dir = Path(args.processed) / args.user
    sessions = args.sessions.split(",") if args.sessions else sorted(p.name for p in user_dir.iterdir() if p.is_dir())
    auth = Authenticator()
    # 목소리: 단어 녹화(그 외 단어 포함)와 예전 숫자 녹화 모두 / 입술: 숫자 녹화만 (숫자별 템플릿)
    patterns = ("word_*.npz", "digit_*.npz") if auth.is_voice else ("digit_*.npz",)
    picked: list[tuple[Path, object]] = []
    for sess in sessions:
        per: dict[tuple, int] = defaultdict(int)
        for p in sorted(f for pat in patterns for f in (user_dir / sess).glob(pat)):
            u = load_utterance(p)
            key = (u.utt_type, u.label)
            if u.is_usable(args.min_valid) and per[key] < args.per_label and (auth.is_voice or u.label.isdigit()):
                per[key] += 1
                picked.append((p, u))

    digit_utts, audios = defaultdict(list), []
    for p, u in picked:
        if u.utt_type == "digit":
            digit_utts[int(u.label)].append(u)
        if auth.is_voice:
            a = clip_audio(p, u.meta)
            if a is not None:
                x, sr, off = a
                audios.append(auth.speech_audio(x, sr, off, u.meta.get("prompt_onsets_sec") or [0.0]))
    if auth.is_voice and not audios:
        sys.exit(f"소리(.wav)가 있는 단어 영상이 없습니다 ({user_dir}). 소리를 녹음하는 새 녹화 도구로 다시 찍어 주세요.")
    if not auth.is_voice:
        missing = [d for d in range(10) if len(digit_utts[d]) < 2]
        if missing:
            sys.exit(f"숫자 {missing} 의 등록 발화가 2개 미만입니다 ({user_dir}, 세션 {sessions}).")

    videos = [v for s in sessions for pat in ("word_*.mp4", "digit_*.mp4")
              for v in sorted((Path(args.raw) / args.user / s).glob(pat))]
    step = max(1, len(videos) // max(1, args.face_videos))
    faces = []
    lmk = FaceLandmarker(video_mode=True)
    try:
        for v in videos[::step][:args.face_videos]:
            _, frames = process_video_full(v, "word", "", args.user, landmarker=lmk)
            faces += [r.aligned_face for r in select_quality_frames(frames, 2)]
    finally:
        lmk.close()
    if not faces:
        sys.exit(f"얼굴 프레임을 찾지 못했습니다: {Path(args.raw) / args.user}")

    auth.enroll(args.user, faces, digit_utts=digit_utts, audios=audios)
    what = f"목소리 {len(audios)}개 ({sum(len(a) for a in audios) / 16000:.0f}초)" if auth.is_voice else \
        f"숫자당 입술 {min(map(len, digit_utts.values()))}~{max(map(len, digit_utts.values()))}개"
    print(f"{args.user} 등록 완료: 세션 {', '.join(sessions)}, {what}, 얼굴 프레임 {len(faces)}장")
    print(f"개인화 템플릿: {auth.templates_path}  (방법: {auth.personal.method})")


if __name__ == "__main__":
    main()
