# 립리딩 웹캠 테스트: 챌린지 단어를 1.5초 간격으로 하나씩 띄우고 녹화 -> 전처리 -> predict -> 판정 표시
# 마이크 음성도 함께 녹음해서 predict 에 넘긴다 (--no-audio 로 끔)
# 학습 체크포인트(configs/lipreading.yaml predict.checkpoints)가 있으면 모델, 없으면 MAR 폴백으로 판정한다
# 사용: python scripts/webcam_lipreading.py                 # space 녹화, q 종료
#       python scripts/webcam_lipreading.py --words 702     # 단어 번호 고정 (configs/challenge_vocab.yaml)
#       python scripts/webcam_lipreading.py --save          # 영상(.mp4)·음성(.wav)·결과를 data/raw/_webcam/ 에 남김
# 공격 흉내: 말하지 않기 / 사진 들기 / 다른 단어 말하기 / 입만 벙긋(소리 없음) -> 탈락해야 정상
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

from src.challenge import pick_words  # noqa: E402
from src.challenge.viseme import syllables  # noqa: E402
from src.challenge.vocab import load_vocab  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.types import Challenge  # noqa: E402
from src.lipreading.audio import save_wav, voice_activity  # noqa: E402
from src.lipreading.mar import check_segments, mar_series, mouth_openings  # noqa: E402
from src.preprocess import process_video  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402

WORDS, _ = load_vocab()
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


def record(cap, words: list[int], slot: float, lead: float, tail: float, mic=None):
    # 반환: 프레임, 타임스탬프(첫 프레임 기준 초), 단어별 표시 시각(첫 프레임 기준 초),
    #       음성(AudioTrack, 0초 = 첫 프레임, mic 가 없으면 None)
    schedule = [(lead + i * slot, lead + (i + 1) * slot, WORDS[w]) for i, w in enumerate(words)]
    total = lead + len(words) * slot + tail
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
    audio = None
    if mic is not None and ts:
        time.sleep(0.15)   # 마지막 음성 블록이 버퍼에 들어올 때까지
        audio = mic.buffer.track_between(t0 + ts[0], t0 + ts[-1] + 1 / 25)
    return frames, ts, [a - ts[0] for a, _, _ in schedule], audio


def save_video(path: Path, frames: list, ts: list) -> float:
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0  # 웹캠 실제 fps
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return fps


def analyse(utt, challenge: Challenge, t0: float, audio=None) -> tuple[object, list[str]]:
    # predict 결과 + 단어별 MAR·목소리 상세 (폴백 임계값 조정 참고용)
    predict_mod = importlib.import_module("src.lipreading.predict")
    cfg = load_config("lipreading")
    res = predict_mod.predict(utt, challenge, t0, audio=audio)
    windows = predict_mod.word_windows(challenge, t0, predict_mod.predict_delay(cfg),
                                       cfg.get("predict", {}).get("tail_sec", 0.5))
    segs = check_segments(mar_series(utt.lip_lm, utt.valid), predict_mod.window_spans(windows, utt.fps), cfg.get("mar"),
                          [syllables(WORDS[w]) for w in challenge.words])
    name = lambda c: WORDS.get(c, "그 외" if c == predict_mod.OTHER else "-")
    voiced = voice_activity(audio, windows, (cfg.get("mar") or {}).get("voice_ratio", 4.0)) if audio is not None else None
    lines = [f"판정 {'통과' if res.passed else '탈락'} | 방법 {res.method}{'+음성' if audio is not None else ''}"
             f" | 점수 {res.challenge_score:.2f} | 얼굴 추적 {utt.valid_ratio:.0%}"]
    for i, (seg, word) in enumerate(zip(segs, challenge.words)):
        top = int(np.argmax(res.probs[i]))
        shown = t0 + i * challenge.slot_sec  # 단어가 화면에 뜬 시각
        when = ", ".join(f"+{p / utt.fps - shown:.2f}s" for p in seg.peak_frames) or "-"
        lines.append(f"{i + 1}. {WORDS[word]} -> 예측 {name(res.pred_words[i])} "
                     f"p={res.probs[i, word]:.2f} (최고 {name(top)}:{res.probs[i, top]:.2f}) | "
                     f"MAR 변화 {seg.range:.2f}, 열림 {seg.peaks}회 [표시 후 {when}] {'O' if seg.passed else 'X'}"
                     + ("" if voiced is None else f" | 목소리 {'O' if voiced[i] else 'X'}"))
    # 단어 구간 밖의 열림 (반응 지연 확인용): 너무 이르거나 늦으면 predict.delay_sec 조정
    inside = {p for s in segs for p in s.peak_frames}
    outside = [p for p in mouth_openings(mar_series(utt.lip_lm, utt.valid), cfg.get("mar")) if p not in inside]
    if outside:
        lines.append("구간 밖 열림: " + ", ".join(f"{p / utt.fps - t0:+.2f}s(첫 단어 기준)" for p in outside))
    return res, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", default="", help="단어 번호, 예: 702 (비우면 혼동 쌍을 피해 무작위)")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--slot-sec", type=float, default=1.5)
    ap.add_argument("--lead-sec", type=float, default=1.0)
    ap.add_argument("--tail-sec", type=float, default=1.0)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="녹화 영상·음성과 결과를 data/raw/_webcam/ 에 저장")
    ap.add_argument("--no-audio", action="store_true", help="마이크를 쓰지 않음 (영상만으로 판정)")
    ap.add_argument("--mic", default=None, help="마이크 장치 번호/이름 (기본: 시스템 기본 마이크)")
    args = ap.parse_args()

    pc = load_config("lipreading").get("predict", {})
    from src.lipreading.predict import checkpoint_candidates

    model = next((ROOT / c for c in checkpoint_candidates(pc) if (ROOT / c).is_file()), None)
    print(f"판정 방법: {'학습 모델 ' + str(model) if model else 'MAR 폴백 (체크포인트 없음)'}")
    mic = None
    if not args.no_audio:
        from src.lipreading.mic import MicRecorder

        mic = MicRecorder(device=int(args.mic) if args.mic and args.mic.isdigit() else args.mic).__enter__()
        print("마이크 녹음: 켜짐 (--no-audio 로 끔)")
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
            words = [int(c) for c in args.words] if args.words else pick_words(args.n, rng=random.Random())
            ch = Challenge("webcam", words, " ".join(WORDS[w] for w in words), args.slot_sec,
                           time.time(), time.time() + 15)
            frames, ts, onsets, audio = record(cap, words, args.slot_sec, args.lead_sec, args.tail_sec, mic)
            if len(frames) < 10:
                continue
            cv2.imshow("lipreading", draw(frames[-1], "", ["분석 중..."]))
            cv2.waitKey(1)
            path = out_dir / f"challenge_{''.join(map(str, words))}_{time.strftime('%H%M%S')}.mp4"
            fps = save_video(path, frames, ts)
            meta = {"prompt_onsets_sec": onsets, "prompt_durations_sec": [args.slot_sec] * len(words),
                    "prompt_texts": [WORDS[w] for w in words]}
            utt = process_video(path, "challenge", "".join(map(str, words)), "webcam", meta, landmarker=lmk)
            if audio is not None:
                save_wav(path.with_suffix(".wav"), audio)   # 영상과 같은 이름 (0번 샘플 = 첫 프레임)
            res, lines = analyse(utt, ch, onsets[0], audio)
            result_lines = [f"챌린지 {ch.text}  (웹캠 {fps:.0f} fps)"] + lines + ["space: 다시 · q: 종료"]
            print("\n".join(result_lines[:-1]) + "\n")
            if args.save:
                path.with_suffix(".json").write_text(json.dumps({
                    **meta, "words": words, "method": res.method, "challenge_score": res.challenge_score,
                    "passed": res.passed, "probs": np.round(res.probs, 4).tolist()}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    finally:
        if mic is not None:
            mic.__exit__(None, None, None)
        lmk.close()
        cap.release()
        cv2.destroyAllWindows()
        tmp.cleanup()


if __name__ == "__main__":
    main()
