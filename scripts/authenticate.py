# 인증 데모: 녹화된 챌린지 영상(--video) 또는 웹캠 실시간(--webcam)
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.auth import Authenticator, consume_challenge  # noqa: E402
from src.challenge import Challenge, ChallengeStore  # noqa: E402
from src.preprocess import process_video_full  # noqa: E402
from src.voice import SR, MicRecorder, clip_audio  # noqa: E402


def _use_syncnet() -> bool:
    from src.common.config import load_config
    return load_config("personalization").get("sync", {}).get("method") == "syncnet"


def from_video(path: Path, user: str):
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if side.get("utt_type") != "challenge":
        sys.exit(f"챌린지 영상이 아닙니다: {path}")
    words = side.get("words", side.get("digits"))
    ch = Challenge(challenge_id=f"file:{path.name}", words=list(words), text=side.get("text", ""),
                   slot_sec=side.get("slot_sec", 1.0), created_at=0.0, expires_at=float("inf"))
    utt, frames = process_video_full(path, "challenge", side["label"], user, meta=side, sync_crops=_use_syncnet())
    snd = clip_audio(path, side)
    return utt, frames, ch, side["prompt_onsets_sec"], side["prompt_durations_sec"], None, snd


def from_webcam(args, user: str):
    import cv2
    import record_session as rs
    store = ChallengeStore()
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit("웹캠을 열 수 없습니다. 카메라 권한과 아이폰 연속성 카메라를 확인하세요.")
    fonts: dict = {}

    def show(frame, text, recording=False, sub=None):
        vis = rs.preview(frame)  # 화면만 거울 모드 + 축소, 저장은 원본
        lines = ([(text, 120, (255, 255, 255))] if text else []) + [(s, 32, (255, 230, 120)) for s in (sub or [])]
        if lines:
            vis = rs.draw_text(vis, lines, fonts)
        if recording:
            cv2.circle(vis, (40, 40), 14, (0, 0, 255), -1)
        cv2.imshow("auth", vis)
        return cv2.waitKey(1) & 0xFF

    while True:
        ok, f = cap.read()
        if not ok:
            sys.exit("카메라에서 영상이 들어오지 않습니다.")
        key = show(f, "", sub=[f"{user} 인증: space 시작, q 종료", "단어가 하나씩 나오면 따라 말하세요"])
        if key == ord("q"):
            sys.exit(0)
        if key == ord(" "):
            break
    ch = store.generate(args.challenge_len, args.slot_sec)
    item = rs.Item("challenge", "".join(map(str, ch.words)), [(rs.WORDS[w], args.slot_sec) for w in ch.words],
                   "", {"words": ch.words, "text": ch.text})
    mic = None if args.no_audio else MicRecorder(device=int(args.mic) if args.mic and args.mic.isdigit() else args.mic)
    frames, ts, onsets, audio, offset = rs.record_clip(cap, item, args.lead_sec, args.tail_sec, show, mic)
    cap.release()
    cv2.destroyAllWindows()
    ch_consumed, err = consume_challenge(store, ch.challenge_id)
    with tempfile.TemporaryDirectory() as tmp:  # 인증 영상은 저장하지 않음
        path = Path(tmp) / "auth.mp4"
        rs.save_clip(path, frames, ts, item, onsets, SimpleNamespace(lead_sec=args.lead_sec, slot_sec=args.slot_sec))
        utt, fr = process_video_full(path, "challenge", item.label, user, sync_crops=_use_syncnet(),
                                     meta=json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))
    snd = (audio, SR, float(offset or 0.0)) if audio is not None and len(audio) else None
    return utt, fr, ch_consumed or ch, onsets, [args.slot_sec] * len(ch.words), err, snd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="녹화 도구로 찍은 challenge_*.mp4 (옆에 .json 필요)")
    src.add_argument("--webcam", action="store_true")
    ap.add_argument("--no-update", action="store_true", help="템플릿 갱신 안 함 (평가할 때)")
    ap.add_argument("--delay", type=float, default=None, help="숫자 표시 후 반응 지연(초), 기본값은 configs/personalization.yaml")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--mic", default=None, help="마이크 장치 번호나 이름")
    ap.add_argument("--challenge-len", type=int, default=3)
    ap.add_argument("--slot-sec", type=float, default=1.5, help="단어 하나당 표시 시간 (녹화 도구와 같게)")
    ap.add_argument("--lead-sec", type=float, default=0.5)
    ap.add_argument("--tail-sec", type=float, default=1.0, help="마지막 숫자 뒤 녹화 시간 (짧으면 마지막 숫자가 잘림)")
    args = ap.parse_args()

    utt, frames, ch, onsets, durations, err, snd = (from_video(Path(args.video), args.user) if args.video
                                                    else from_webcam(args, args.user))
    auth = Authenticator(delay_sec=args.delay)
    audio, sr, off = snd if snd else (None, SR, 0.0)
    if auth.is_voice and audio is None:
        print("[warn] 소리가 없어 목소리 개인화와 입-소리 동기 검사를 할 수 없습니다.")
    d, updated = auth.authenticate(args.user, utt, frames, ch, onsets, durations, err, update=not args.no_update,
                                   audio=audio, sr=sr, audio_offset=off)
    s = d.scores
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    print(f"\n챌린지 {ch.words} ({ch.text})")
    name = {"voice": "목소리"}.get(s["personal_method"], "입술")
    per = f" (숫자별 {', '.join(f'{x:.2f}' for x in s['personal_per_digit'])})" if s.get("personal_per_digit") else ""
    sync = f" | 입-소리 동기 {fmt(s['sync'])}" if s["personal_method"] == "voice" else ""
    print(f"얼굴 {fmt(s['face'])} (최소 {fmt(s['face_min'])}) | 립리딩 {fmt(s['challenge'])} | "
          f"{name} 개인화 {fmt(s['personal'])}{per}{sync}")
    if s["skipped"]:
        print(f"건너뜀: {', '.join(s['skipped'])} (모델 연결 전)")
    print(f"결과: {'통과' if d.accepted else '거부'}" + (f" ({', '.join(d.reasons)})" if d.reasons else "")
          + (f" | {name} 템플릿 갱신함" if updated else ""))

if __name__ == "__main__":
    main()
