# 립리딩 웹캠 테스트: 챌린지 숫자를 1초 간격으로 하나씩 띄우고 녹화 -> 전처리 -> predict -> 판정 표시
# 학습 체크포인트(configs/lipreading.yaml predict.checkpoint)가 있으면 모델, 없으면 MAR 폴백으로 판정한다
# 사용: python scripts/webcam_lipreading.py                 # space 녹화, q 종료
#       python scripts/webcam_lipreading.py --digits 372    # 숫자 고정
#       python scripts/webcam_lipreading.py --save          # 녹화 영상을 data/raw/_webcam/ 에 남김 (기본: 임시 폴더에서 삭제)
# 공격 흉내: 녹화 중 말하지 않기 / 사진 들기 / 다른 숫자 말하기 -> 탈락해야 정상
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge import pick_digits  # noqa: E402
from src.challenge.vocab import load_vocab  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.types import Challenge  # noqa: E402
from src.lipreading.mar import check_segments, mar_series, mouth_openings  # noqa: E402
from src.preprocess import process_video  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402

KOREAN_DIGITS, _ = load_vocab()
FONTS = ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
         "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]
_font_cache: dict[int, ImageFont.ImageFont] = {}


def font(size: int) -> ImageFont.ImageFont:
    if size not in _font_cache:
        path = next((p for p in FONTS if Path(p).exists()), None)
        _font_cache[size] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _font_cache[size]


def draw(frame: np.ndarray, big: str = "", lines: list[str] | None = None, rec: bool = False) -> np.ndarray:
    vis = cv2.flip(frame, 1)  # 화면만 거울 모드
    img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    w, h = img.size
    if big:
        f = font(140)
        tw = d.textlength(big, font=f)
        d.text(((w - tw) / 2, h / 2 - 90), big, font=f, fill=(255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0))
    for i, s in enumerate(lines or []):
        d.text((16, 14 + i * 34), s, font=font(26), fill=(255, 235, 140), stroke_width=2, stroke_fill=(0, 0, 0))
    vis = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    if rec:
        cv2.circle(vis, (w - 30, 30), 12, (0, 0, 255), -1)
    return vis


def record(cap, digits: list[int], slot: float, lead: float, tail: float):
    # 반환: 프레임, 타임스탬프(첫 프레임 기준 초), 숫자별 표시 시각(첫 프레임 기준 초)
    schedule = [(lead + i * slot, lead + (i + 1) * slot, KOREAN_DIGITS[d]) for i, d in enumerate(digits)]
    total = lead + len(digits) * slot + tail
    frames, ts, t0 = [], [], time.perf_counter()
    while True:
        ok, f = cap.read()
        now = time.perf_counter() - t0
        if not ok or now > total:
            break
        frames.append(f)
        ts.append(now)
        text = next((s for a, b, s in schedule if a <= now < b), "")
        cv2.imshow("lipreading", draw(f, text, ["준비..." if now < lead else ""], rec=True))
        cv2.waitKey(1)
    return frames, ts, [a - ts[0] for a, _, _ in schedule]


def save_video(path: Path, frames: list, ts: list) -> float:
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0  # 웹캠 실제 fps
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return fps


def analyse(utt, challenge: Challenge, t0: float) -> tuple[object, list[str]]:
    # predict 결과 + 숫자별 MAR 상세 (폴백 임계값 조정 참고용)
    predict_mod = importlib.import_module("src.lipreading.predict")
    cfg = load_config("lipreading")
    res = predict_mod.predict(utt, challenge, t0)
    windows = predict_mod.digit_windows(challenge, t0, cfg.get("delay_sec", 0.4),
                                        cfg.get("predict", {}).get("tail_sec", 0.5))
    segs = check_segments(mar_series(utt.lip_lm, utt.valid), predict_mod.window_spans(windows, utt.fps), cfg.get("mar"))
    lines = [f"판정 {'통과' if res.passed else '탈락'} | 방법 {res.method} | 점수 {res.challenge_score:.2f}"
             f" | 얼굴 추적 {utt.valid_ratio:.0%}"]
    for i, (seg, digit) in enumerate(zip(segs, challenge.digits)):
        top = int(np.argmax(res.probs[i]))
        shown = t0 + i * challenge.slot_sec  # 숫자가 화면에 뜬 시각
        when = ", ".join(f"+{p / utt.fps - shown:.2f}s" for p in seg.peak_frames) or "-"
        lines.append(f"{i + 1}. {digit}({KOREAN_DIGITS[digit]}) -> 예측 {res.pred_digits[i]} "
                     f"p={res.probs[i, digit]:.2f} (최고 {top}:{res.probs[i, top]:.2f}) | "
                     f"MAR 변화 {seg.range:.2f}, 열림 {seg.peaks}회 [표시 후 {when}] {'O' if seg.passed else 'X'}")
    # 숫자 구간 밖의 열림 (반응 지연 확인용): 너무 이르거나 늦으면 delay_sec 조정
    inside = {p for s in segs for p in s.peak_frames}
    outside = [p for p in mouth_openings(mar_series(utt.lip_lm, utt.valid), cfg.get("mar")) if p not in inside]
    if outside:
        lines.append("구간 밖 열림: " + ", ".join(f"{p / utt.fps - t0:+.2f}s(첫 숫자 기준)" for p in outside))
    return res, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--digits", default="", help="예: 372 (비우면 혼동 쌍을 피해 무작위)")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--slot-sec", type=float, default=1.0)
    ap.add_argument("--lead-sec", type=float, default=1.0)
    ap.add_argument("--tail-sec", type=float, default=1.0)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="녹화 영상과 결과를 data/raw/_webcam/ 에 저장")
    args = ap.parse_args()

    model = ROOT / load_config("lipreading").get("predict", {}).get("checkpoint", "")
    print(f"판정 방법: {'학습 모델 ' + str(model) if model.is_file() else 'MAR 폴백 (체크포인트 없음)'}")
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit("웹캠을 열 수 없습니다.")
    lmk = FaceLandmarker(ROOT / "models/face_landmarker.task", video_mode=True)
    tmp = tempfile.TemporaryDirectory()
    out_dir = ROOT / "data/raw/_webcam" if args.save else Path(tmp.name)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_lines: list[str] = ["space: 챌린지 녹화 · q: 종료"]
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            cv2.imshow("lipreading", draw(f, "", result_lines))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key != ord(" "):
                continue
            digits = [int(c) for c in args.digits] if args.digits else pick_digits(args.n, rng=random.Random())
            ch = Challenge("webcam", digits, " ".join(KOREAN_DIGITS[d] for d in digits), args.slot_sec,
                           time.time(), time.time() + 15)
            frames, ts, onsets = record(cap, digits, args.slot_sec, args.lead_sec, args.tail_sec)
            if len(frames) < 10:
                continue
            cv2.imshow("lipreading", draw(frames[-1], "", ["분석 중..."]))
            cv2.waitKey(1)
            path = out_dir / f"challenge_{''.join(map(str, digits))}_{time.strftime('%H%M%S')}.mp4"
            fps = save_video(path, frames, ts)
            meta = {"prompt_onsets_sec": onsets, "prompt_durations_sec": [args.slot_sec] * len(digits)}
            utt = process_video(path, "challenge", "".join(map(str, digits)), "webcam", meta, landmarker=lmk)
            res, lines = analyse(utt, ch, onsets[0])
            result_lines = [f"챌린지 {ch.text}  (웹캠 {fps:.0f} fps)"] + lines + ["space: 다시 · q: 종료"]
            print("\n".join(result_lines[:-1]) + "\n")
            if args.save:
                path.with_suffix(".json").write_text(json.dumps({
                    **meta, "digits": digits, "method": res.method, "challenge_score": res.challenge_score,
                    "passed": res.passed, "probs": np.round(res.probs, 4).tolist()}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    finally:
        lmk.close()
        cap.release()
        cv2.destroyAllWindows()
        tmp.cleanup()


if __name__ == "__main__":
    main()
