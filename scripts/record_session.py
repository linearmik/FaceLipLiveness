# 데이터 수집 녹화 도구: space 녹화, r 마지막 다시, s 건너뛰기, q 종료
# 종류(--types): word 챌린지 단어 단독 -> word_<번호>_r1.mp4, other 챌린지에 없는 단어("그 외") -> word_other_r1.mp4,
#   ("그 외" 중 hard_distractors 는 --hard-reps 번), fixed 고정 개인 문장, challenge 랜덤 단어 시퀀스, digit 예전 숫자 단독 (기본값 아님)
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge import pick_words  # noqa: E402
from src.challenge.vocab import KOREAN_DIGITS, OTHER_LABEL, load_distractors, load_hard_distractors, load_vocab  # noqa: E402

# 단어 표기 + 혼동쌍 + "그 외" 단어는 configs/challenge_vocab.yaml 에서 관리
WORDS, _ = load_vocab()
DISTRACTORS = load_distractors()
HARD_DISTRACTORS = set(load_hard_distractors())  # 잘못 통과되는 "그 외" 단어, --hard-reps 만큼 찍는다

FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


@dataclass
class Item:
    utt_type: str
    label: str
    prompts: list[tuple[str, float]]   # (화면 문구, 표시 시간)
    preview: str
    meta: dict = field(default_factory=dict)


def load_font(size: int) -> ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    print("[warn] 한글 폰트를 찾지 못했습니다. 글자가 깨질 수 있습니다.")
    return ImageFont.load_default()


def draw_text(img: np.ndarray, lines: list[tuple[str, int, tuple]], font_cache: dict) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    W, H = pil.size
    k = W / 1280  # 해상도에 맞춰 글자 크기 조정
    y = int(H * 0.04)
    for text, size, color in lines:
        size = max(12, int(size * k))
        if size not in font_cache:
            font_cache[size] = load_font(size)
        font = font_cache[size]
        w = d.textlength(text, font=font)
        d.text(((W - w) / 2, y), text, font=font, fill=color, stroke_width=3, stroke_fill=(0, 0, 0))
        y += int(size * 1.3)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def preview(frame: np.ndarray, max_w: int = 960) -> np.ndarray:
    # 1920 폭 그대로 매 프레임 그리면 렉이 걸림
    vis = cv2.flip(frame, 1)
    if vis.shape[1] > max_w:
        k = max_w / vis.shape[1]
        vis = cv2.resize(vis, (max_w, int(vis.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return vis


def build_items(args, rng: random.Random) -> list[Item]:
    items: list[Item] = []
    types = args.types.split(",")
    if "word" in types:
        word_items = [
            Item("word", str(w), [(WORDS[w], args.slot_sec)], f"{WORDS[w]} ({w})")
            for w in sorted(WORDS) for _ in range(args.word_reps)
        ]
        rng.shuffle(word_items)
        items += word_items
    if "other" in types:
        other_items = [
            Item("word", OTHER_LABEL, [(t, args.slot_sec)], f"{t} (그 외)", {"text": t})
            for t in DISTRACTORS
            for _ in range(max(args.other_reps, args.hard_reps) if t in HARD_DISTRACTORS else args.other_reps)
        ]
        rng.shuffle(other_items)
        items += other_items
    if "digit" in types:
        digit_items = [
            Item("digit", str(d), [(KOREAN_DIGITS[d], args.slot_sec)], f"{KOREAN_DIGITS[d]} ({d})")
            for d in range(10) for _ in range(args.digit_reps)
        ]
        rng.shuffle(digit_items)
        items += digit_items
    if "fixed" in types:
        if not args.fixed_text:
            sys.exit("--fixed-text 로 고정 개인 문장을 넣어 주세요.")
        label = args.imitate or "fixed"
        preview = f"{args.imitate} 문장 따라 하기: {args.fixed_text}" if args.imitate else args.fixed_text
        meta = {"text": args.fixed_text, "owner": args.imitate or args.speaker, "imitation": bool(args.imitate)}
        items += [Item("fixed", label, [(args.fixed_text, args.fixed_sec)], preview, dict(meta))
                  for _ in range(args.fixed_reps)]
    if "challenge" in types:
        for _ in range(args.challenges):
            ws = pick_words(args.challenge_len, rng=rng)
            items.append(Item(
                "challenge", "".join(map(str, ws)),
                [(WORDS[w], args.slot_sec) for w in ws],
                "랜덤 단어 (하나씩 나타나요)",
                {"words": ws, "text": " ".join(WORDS[w] for w in ws)},
            ))
    return items


def skip_done(items: list[Item], session_dir: Path) -> list[Item]:
    # --resume: 이미 저장된 만큼 빼고 남은 것만
    done: dict[tuple, int] = {}
    for js in session_dir.glob("*.json"):
        if js.name == "meta.json" or not js.with_suffix(".mp4").exists():
            continue
        m = json.loads(js.read_text(encoding="utf-8"))
        key = ("challenge",) if m.get("utt_type") == "challenge" else (m.get("utt_type"), m.get("label"), m.get("text"))
        done[key] = done.get(key, 0) + 1
    out = []
    for it in items:
        key = ("challenge",) if it.utt_type == "challenge" else (it.utt_type, it.label, it.meta.get("text"))
        if done.get(key, 0) > 0:
            done[key] -= 1
        else:
            out.append(it)
    return out


def next_path(session_dir: Path, item: Item) -> Path:
    stem = "fixed" if item.label == "fixed" else f"{item.utt_type}_{item.label}"
    r = 1
    while (session_dir / f"{stem}_r{r}.mp4").exists():
        r += 1
    return session_dir / f"{stem}_r{r}.mp4"


def record_clip(cap, item: Item, lead: float, tail: float, show, mic=None):
    # 반환 (frames, ts, onsets, audio, audio_offset_sec), mic 이 없으면 audio 는 None
    schedule, t = [], lead
    for text, dur in item.prompts:
        schedule.append((t, t + dur, text))
        t += dur
    total = t + tail
    frames, ts = [], []
    if mic is not None:
        mic.start()
    t0 = time.perf_counter()
    while True:
        ok, f = cap.read()
        now = time.perf_counter() - t0
        if not ok or now > total:
            break
        frames.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])  # 원본으로 들고 있으면 6초에 1GB 넘어 맥이 멈춤
        ts.append(now)
        text = next((s for a, b, s in schedule if a <= now < b), "")
        show(f, text, recording=True)
    onsets = [a - ts[0] for a, _, _ in schedule] if ts else []
    audio, offset = None, None
    if mic is not None:
        audio = mic.stop()
        if mic.start_time is not None and ts:
            offset = mic.start_time - (t0 + ts[0])  # 소리 시작 시각 - 영상 첫 프레임 시각
    return frames, ts, onsets, audio, offset


def save_clip(path: Path, frames: list, ts: list, item: Item, onsets: list, args,
              audio=None, audio_offset=None) -> float:
    # 웹캠 실제 fps 는 표기와 다를 수 있어 타임스탬프로 계산
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0
    decode = lambda f: cv2.imdecode(f, cv2.IMREAD_COLOR) if f.ndim == 1 else f
    h, w = decode(frames[0]).shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(decode(f))
    vw.release()
    sidecar = {
        "utt_type": item.utt_type, "label": item.label, "fps_measured": round(fps, 3),
        "lead_sec": args.lead_sec, "slot_sec": args.slot_sec,
        "prompt_onsets_sec": [round(o, 3) for o in onsets],
        "prompt_durations_sec": [d for _, d in item.prompts],
        "prompt_texts": [t for t, _ in item.prompts],
        "recorded_at": time.time(), **item.meta,
    }
    if audio is not None and len(audio):
        from src.voice import SR, write_wav
        write_wav(path.with_suffix(".wav"), audio, SR)
        sidecar.update(audio_sr=SR, audio_offset_sec=round(float(audio_offset or 0.0), 4))
    path.with_suffix(".json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    return fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True, help="예: S001")
    ap.add_argument("--session", default=f"{date.today():%Y%m%d}_s1")
    ap.add_argument("--types", default="word,other,fixed,challenge", help="word, other, fixed, challenge, digit")
    ap.add_argument("--word-reps", type=int, default=5, help="단어별 반복 횟수")
    ap.add_argument("--other-reps", type=int, default=1, help="'그 외' 단어별 반복 횟수")
    ap.add_argument("--hard-reps", type=int, default=3,
                    help="잘못 통과되는 '그 외' 단어(challenge_vocab.yaml hard_distractors) 반복 횟수")
    ap.add_argument("--digit-reps", type=int, default=3)
    ap.add_argument("--fixed-text", default="")
    ap.add_argument("--fixed-reps", type=int, default=5)
    ap.add_argument("--fixed-sec", type=float, default=3.0)
    ap.add_argument("--imitate", default="", help="모방 녹화: 따라 할 사람 ID (예: S001)")
    ap.add_argument("--challenges", type=int, default=10)
    ap.add_argument("--challenge-len", type=int, default=3)
    ap.add_argument("--slot-sec", type=float, default=1.5, help="단어(숫자) 하나당 표시 시간")
    ap.add_argument("--lead-sec", type=float, default=0.5)
    ap.add_argument("--tail-sec", type=float, default=1.0, help="마지막 문구 뒤 녹화 시간 (반응이 늦어 0.5초면 마지막 숫자가 잘림)")
    ap.add_argument("--light", default="normal", help="bright / normal / backlight")
    ap.add_argument("--glasses", action="store_true")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="이 세션에 이미 찍은 것은 건너뛰고 남은 것만 녹화")
    ap.add_argument("--no-audio", action="store_true", help="마이크 녹음 끄기 (기본: 영상과 함께 16kHz wav 저장)")
    ap.add_argument("--mic", default=None, help="마이크 장치 번호나 이름 (python -m sounddevice 로 목록 확인)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "data/raw"))
    args = ap.parse_args()
    if args.imitate:
        if args.imitate == args.speaker:
            sys.exit("--imitate 에는 다른 사람 ID를 넣어 주세요.")
        args.types = "fixed"
        if "--fixed-reps" not in sys.argv:
            args.fixed_reps = 20

    session_dir = Path(args.out) / args.speaker / args.session
    session_dir.mkdir(parents=True, exist_ok=True)
    meta_path = session_dir / "meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({
            "speaker_id": args.speaker, "session": args.session, "date": f"{date.today()}",
            "light": args.light, "glasses": args.glasses, "camera_index": args.cam,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    items = build_items(args, random.Random(args.seed))
    if args.resume:
        n = len(items)
        items = skip_done(items, session_dir)
        print(f"[resume] 이미 찍은 {n - len(items)}개 건너뜀, 남은 {len(items)}개")
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit("웹캠을 열 수 없습니다. 카메라 권한을 확인하세요.")
    mic = None
    if not args.no_audio:
        from src.voice import MicRecorder
        mic = MicRecorder(device=int(args.mic) if args.mic and args.mic.isdigit() else args.mic)
    fonts: dict = {}

    def show(frame, text, recording=False, sub=None):
        vis = preview(frame)
        lines = [(text, 120, (255, 255, 255))] if text else []
        if sub:
            lines += [(s, 32, (255, 230, 120)) for s in sub]
        if lines:
            vis = draw_text(vis, lines, fonts)
        if recording:
            cv2.circle(vis, (40, 40), 14, (0, 0, 255), -1)
        cv2.imshow("record", vis)
        return cv2.waitKey(1) & 0xFF

    i, last_path = 0, None
    while i < len(items):
        item = items[i]
        ok, f = cap.read()
        if not ok:
            break
        key = show(f, "", sub=[f"[{i + 1}/{len(items)}] {item.utt_type}", f"다음: {item.preview}",
                               "space 녹화 · r 다시 · s 건너뛰기 · q 종료"])
        if key == ord("q"):
            break
        if key == ord("s"):
            i += 1
            continue
        if key == ord("r") and last_path is not None:
            last_path.unlink(missing_ok=True)
            last_path.with_suffix(".json").unlink(missing_ok=True)
            last_path.with_suffix(".wav").unlink(missing_ok=True)
            print(f"[redo] {last_path.name}")
            i, last_path = i - 1, None
            continue
        if key != ord(" "):
            continue
        frames, ts, onsets, audio, offset = record_clip(cap, item, args.lead_sec, args.tail_sec, show, mic)
        if len(frames) < 5:
            print("[warn] 프레임이 너무 적어 저장하지 않았습니다.")
            continue
        path = next_path(session_dir, item)
        fps = save_clip(path, frames, ts, item, onsets, args, audio, offset)
        snd = f", 소리 {len(audio) / 16000:.1f}s (어긋남 {offset:+.3f}s)" if audio is not None and len(audio) else ""
        print(f"[saved] {path.relative_to(Path(args.out))}  {len(frames)} frames, {fps:.1f} fps{snd}")
        if mic is not None and (audio is None or not len(audio)):
            print("[warn] 소리가 녹음되지 않았습니다. 마이크 권한(시스템 설정 > 개인정보 보호 > 마이크)을 확인하세요.")
        last_path = path
        i += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n저장 위치: {session_dir}")


if __name__ == "__main__":
    main()
