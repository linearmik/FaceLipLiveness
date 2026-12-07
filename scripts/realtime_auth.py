# 실시간 인증 데모 (OpenCV 창): 모델 미리 불러오기 -> 얼굴 확인 -> 단어 챌린지 -> 판정
# 카메라 읽기는 녹화 도구처럼 가볍게(읽은 시각 기록 + 화면), 전처리는 작업 스레드에서 동시에 (영상 저장 없음)
# 점수는 마지막 결과 화면에만 보여 준다
# 사용: python scripts/realtime_auth.py --user S001          (먼저 scripts/enroll_user.py 로 등록)
#       평가: --actual <실제 카메라 앞 사람> --no-update 로 시도를 모은 뒤 scripts/eval_realtime.py
# 키: space 시작/다시, q 종료
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import record_session as rs  # noqa: E402
from src.auth import Authenticator, consume_challenge, face_samples  # noqa: E402
from src.challenge import ChallengeStore  # noqa: E402
from src.common.types import Decision, FrameResult  # noqa: E402
from src.fusion import face_gate, fused_score, log_decision, reason_text  # noqa: E402
from src.preprocess import frames_to_utterance, process_frame  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402
from src.preprocess.pipeline import _target_source_indices  # noqa: E402
from src.voice import SR, MicRecorder  # noqa: E402

LANDMARKER = ROOT / "models" / "face_landmarker.task"
WIN = "realtime auth"
# 글자 색은 RGB (record_session.draw_text 가 PIL 로 그림)
GREEN, RED, WHITE, GRAY, YELLOW = (120, 230, 120), (255, 90, 90), (255, 255, 255), (190, 190, 190), (255, 230, 120)


class LiveFrames:
    # 카메라 프레임을 바로 전처리 (학습, 녹화 평가와 같은 process_frame)
    def __init__(self, sync_crops: bool):
        self.lmk = FaceLandmarker(LANDMARKER, video_mode=True)
        self.sync_crops, self.t0 = sync_crops, time.perf_counter()

    def __call__(self, frame: np.ndarray, t: float | None = None) -> FrameResult:
        # t: 카메라에서 읽은 시각 (time.perf_counter). 없으면 지금
        r = process_frame(frame, (time.perf_counter() if t is None else t) - self.t0, self.lmk)
        if self.sync_crops and r.face_found:
            from src.voice.syncnet import face_crop
            r.sync_crop = face_crop(frame, r.bbox)
        return r


class FrameWorker(threading.Thread):
    # 전처리를 카메라 루프 밖에서: 루프가 느려지면 카메라에 쌓인 예전 프레임을 받아 읽은 시각과 실제 찍힌 시각이
    # 어긋나고, 소리와 입이 맞지 않게 된다 (입-소리 동기, 소리에 기대는 립리딩이 떨어짐)
    def __init__(self, live: LiveFrames):
        super().__init__(daemon=True)
        self.live, self.q = live, queue.Queue()
        self.results: dict[int, FrameResult] = {}
        self.latest: FrameResult | None = None

    def run(self) -> None:
        while (item := self.q.get()) is not None:
            i, frame, t = item
            self.results[i] = self.latest = self.live(frame, t)

    def finish(self) -> list[FrameResult]:
        self.q.put(None)
        self.join()
        return [self.results[i] for i in range(len(self.results))]


def drain(cap, max_frames: int = 10) -> None:
    # 카메라 버퍼에 쌓인 예전 프레임 버리기 (새 프레임을 기다리기 시작하면 다 비운 것)
    for _ in range(max_frames):
        t = time.perf_counter()
        cap.grab()
        if time.perf_counter() - t > 0.015:
            break


class Screen:
    def __init__(self):
        self.fonts: dict = {}

    def show(self, frame: np.ndarray, lines: list[tuple[str, int, tuple]], face: FrameResult | None = None,
             recording: bool = False, dim: float = 1.0) -> int:
        vis = rs.preview(frame)  # 좌우 반전 + 960 폭
        if dim < 1.0:
            vis = (vis * dim).astype(np.uint8)
        if face is not None and face.face_found:
            k, w = vis.shape[1] / frame.shape[1], vis.shape[1]
            x1, y1, x2, y2 = face.bbox * k
            cv2.rectangle(vis, (int(w - x2), int(y1)), (int(w - x1), int(y2)), GREEN, 2)
        if lines:
            vis = rs.draw_text(vis, lines, self.fonts)
        if recording:
            cv2.circle(vis, (30, 30), 10, (0, 0, 255), -1)
        cv2.imshow(WIN, vis)
        return cv2.waitKey(1) & 0xFF


def word_name(w: int) -> str:
    if w < 0:
        return "?"
    return rs.WORDS.get(w, "그 외")


def fmt(v, spec: str = ".2f") -> str:
    return "-" if v is None else format(v, spec)


def result_lines(d: Decision, thr, words: list[int] | None, info: dict) -> list[tuple[str, int, tuple]]:
    s = d.scores
    ok = lambda v, t: v is not None and v >= t
    lines = [("통과" if d.accepted else "거부", 100, GREEN if d.accepted else RED)]
    lines += [(reason_text(r), 32, (255, 200, 200)) for r in d.reasons]
    lines.append(("", 16, WHITE))
    if words:
        lines.append((f"챌린지: {' '.join(word_name(w) for w in words)}", 30, YELLOW))
    lines.append((f"얼굴 {fmt(s.get('face'))} (기준 {thr.face_thr:.2f}) · 최소 {fmt(s.get('face_min'))} "
                  f"(기준 {thr.face_min_thr:.2f})", 28,
                  GREEN if ok(s.get("face"), thr.face_thr) and ok(s.get("face_min"), thr.face_min_thr) else RED))
    if words:
        pred = s.get("challenge_pred")
        said = " ".join(word_name(w) for w in pred) if pred else "-"
        lines.append((f"립리딩 {fmt(s.get('challenge'))} (기준 {thr.challenge_thr:.2f}, "
                      f"{s.get('challenge_method') or '건너뜀'}) 인식: {said}", 28,
                      GREEN if ok(s.get("challenge"), thr.challenge_thr) else RED))
        lines.append((f"목소리 {fmt(s.get('personal'))} (기준 {thr.personal_thr:.2f})", 28,
                      GREEN if ok(s.get("personal"), thr.personal_thr) else RED))
        lines.append((f"입-소리 동기 {fmt(s.get('sync'))} (기준 {thr.sync_thr:.2f})", 28,
                      GREEN if ok(s.get("sync"), thr.sync_thr) else RED))
    lines.append((f"융합 점수 {fmt(d.fused_score)}", 28, WHITE))
    lines.append(("", 12, WHITE))
    lines.append((" · ".join(f"{k} {v}" for k, v in info.items()), 22, GRAY))
    lines.append(("space 다시, q 종료", 24, GRAY))
    return lines


def read(cap) -> np.ndarray:
    ok, f = cap.read()
    if not ok:
        sys.exit("카메라에서 영상이 들어오지 않습니다.")
    return f


def wait_start(cap, scr: Screen, live: LiveFrames, user: str) -> bool:
    # 얼굴 박스만 보여 주며 대기, space 시작 / q 종료
    while True:
        f = read(cap)
        r = live(f)
        msg = "카메라를 봐 주세요" if r.face_found else "얼굴이 보이지 않습니다"
        key = scr.show(f, [(msg, 48, WHITE), (f"{user} 인증: space 시작, q 종료", 28, YELLOW)], face=r)
        if key == ord("q"):
            return False
        if key == ord(" "):
            return True


def capture(cap, scr: Screen, live: LiveFrames, sec: float, lines, schedule=None, done=None, on_end=None):
    # sec 동안 프레임을 받아 읽은 시각을 기록하고, 전처리는 작업 스레드로. schedule: [(시작, 끝, 단어)] 이면 단어를
    # 하나씩 보여 줌. done: 다 찍은 뒤 전처리가 끝나길 기다리는 동안 보여 줄 문구, on_end: 다 찍은 즉시 (마이크 끄기)
    # 반환 (결과, 시각, t0, 마지막 프레임, 남은 전처리를 기다린 초)
    worker = FrameWorker(live)
    worker.start()
    ts, last = [], None
    drain(cap)
    t0 = time.perf_counter()
    while True:
        f = read(cap)
        t = time.perf_counter()
        now = t - t0
        if now > sec:
            break
        worker.q.put((len(ts), f, t))
        ts.append(now)
        last = f
        text = next((w for a, b, w in schedule if a <= now < b), "") if schedule else None
        shown = [(text, 110, WHITE)] if schedule else lines
        if scr.show(f, shown, face=worker.latest, recording=schedule is not None) == ord("q"):
            sys.exit(0)
    if on_end:
        on_end()
    if done:
        scr.show(last, done, dim=0.4)
    t_wait = time.perf_counter()
    results = worker.finish()
    return results, ts, t0, last, time.perf_counter() - t_wait


def resample(results: list[FrameResult], ts: list[float]) -> tuple[list[FrameResult], float]:
    # 녹화 영상 평가(process_video_full)와 같게 25fps 로 고른다
    fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 30.0
    return [results[i] for i in _target_source_indices(len(results), fps)], fps


def run_once(args, cap, scr: Screen, live: LiveFrames, auth: Authenticator, store: ChallengeStore,
             mic: MicRecorder | None) -> tuple[Decision, list[int] | None, dict, np.ndarray]:
    from src import face
    thr = auth.thr

    # 1) 얼굴 확인: 다른 얼굴이면 챌린지 없이 바로 거부
    res, ts, _, last, _ = capture(cap, scr, live, args.face_sec, [("얼굴 확인 중", 48, WHITE)])
    res25, fps = resample(res, ts)
    faces = face_samples(res25, auth.face_cfg)
    fs = face.verify(args.user, faces) if faces else None
    valid = float(np.mean([r.face_found for r in res25])) if res25 else 0.0
    reasons = face_gate(fs, thr, valid)
    if reasons:
        scores = {"face": fs.similarity if fs else None, "face_min": fs.min_similarity if fs else None}
        d = Decision(False, reasons, scores, fused_score(scores, thr.fusion_weights))
        log_decision(auth.audit_path, args.user, "-", d, actual_user=args.actual)
        return d, None, {"카메라": f"{fps:.0f}fps"}, last

    # 2) 단어 챌린지: 단어를 하나씩 보여 주며 녹화 (프레임은 바로 전처리, 소리는 마이크)
    ch = store.generate(args.challenge_len, args.slot_sec)
    schedule, t = [], args.lead_sec
    for w in ch.words:
        schedule.append((t, t + args.slot_sec, word_name(w)))
        t += args.slot_sec
    if mic is not None:
        mic.start()
    snd: dict = {}
    res, ts, t0, last, wait = capture(cap, scr, live, t + args.tail_sec, None, schedule, [("판정 중...", 48, WHITE)],
                                      on_end=(lambda: snd.update(audio=mic.stop())) if mic is not None else None)
    audio, offset = snd.get("audio"), 0.0
    if mic is not None:
        if mic.start_time is not None and ts:
            offset = mic.start_time - (t0 + ts[0])
    onsets = [a - ts[0] for a, _, _ in schedule]

    # 3) 판정: 얼굴 + 립리딩 + 목소리 + 입-소리 동기 -> ⑥ 융합 -> 감사로그
    t_proc = time.perf_counter()
    res25, fps = resample(res, ts)
    label = "".join(map(str, ch.words))
    meta = {"words": ch.words, "text": ch.text, "prompt_onsets_sec": onsets,
            "prompt_durations_sec": [args.slot_sec] * len(ch.words)}
    utt = frames_to_utterance(res25, "challenge", label, args.user, meta)
    consumed, err = consume_challenge(store, ch.challenge_id)
    has_audio = audio is not None and len(audio) > 0
    d, updated = auth.authenticate(args.user, utt, res25, consumed or ch, onsets, meta["prompt_durations_sec"], err,
                                   update=not args.no_update, audio=audio if has_audio else None, sr=SR,
                                   audio_offset=offset, actual_user=args.actual)
    info = {"판정": f"{time.perf_counter() - t_proc + wait:.1f}초", "카메라": f"{fps:.0f}fps",
            "전처리 대기": f"{wait:.1f}초"}
    if updated:
        info["템플릿"] = "갱신함"
    if not has_audio:
        info["소리"] = "없음"
    return d, ch.words, info, last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--mic", default=None, help="마이크 장치 번호나 이름")
    ap.add_argument("--no-audio", action="store_true", help="마이크 없이 (목소리, 입-소리 동기는 거부로 나옴)")
    ap.add_argument("--no-update", action="store_true", help="템플릿 갱신 안 함 (평가할 때)")
    ap.add_argument("--actual", default=None,
                    help="평가용: 실제로 카메라 앞에 있는 사람 ID (--user 와 같으면 본인, 다르면 타인 시도로 기록)")
    ap.add_argument("--face-sec", type=float, default=1.0, help="얼굴 확인 시간")
    ap.add_argument("--challenge-len", type=int, default=3)
    ap.add_argument("--slot-sec", type=float, default=1.5, help="단어 하나당 표시 시간 (녹화 도구와 같게)")
    ap.add_argument("--lead-sec", type=float, default=0.5)
    ap.add_argument("--tail-sec", type=float, default=1.0, help="마지막 단어 뒤 녹화 시간")
    args = ap.parse_args()

    from src.face.store import load_db
    if args.user not in load_db():
        sys.exit(f"얼굴이 등록되지 않은 사용자입니다: {args.user} (scripts/enroll_user.py 로 먼저 등록)")

    print("모델 불러오는 중...")
    t = time.perf_counter()
    auth = Authenticator()
    status = auth.warmup()
    print(f"모델 준비 {time.perf_counter() - t:.1f}초: {status}")
    if auth.is_voice and args.user not in getattr(auth.personal, "clips", {}):
        sys.exit(f"목소리가 등록되지 않은 사용자입니다: {args.user} (scripts/enroll_user.py 로 먼저 등록)")

    mic = None
    if not args.no_audio:
        mic = MicRecorder(device=int(args.mic) if args.mic and args.mic.isdigit() else args.mic)
        mic.start()  # 마이크를 미리 열어 둠 (처음 열 때 0.3초 대기)
        mic.stop()
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        sys.exit("웹캠을 열 수 없습니다. 카메라 권한을 확인하세요.")
    live = LiveFrames(sync_crops=auth.sync_cfg.get("method") == "syncnet")
    scr, store = Screen(), ChallengeStore()
    try:
        if not wait_start(cap, scr, live, args.user):
            return
        while True:
            d, words, info, last = run_once(args, cap, scr, live, auth, store, mic)
            lines = result_lines(d, auth.thr, words, info)
            print(f"[{'통과' if d.accepted else '거부'}] {d.reasons} {d.scores} fused={fmt(d.fused_score)} {info}")
            key = 0
            while key not in (ord("q"), ord(" ")):  # 결과 화면: space 다시, q 종료
                key = scr.show(last, lines, dim=0.35)
                read(cap)  # 카메라 버퍼가 밀리지 않게 계속 읽어 둠
            if key == ord("q"):
                return
    finally:
        cap.release()
        live.lmk.close()
        if mic is not None:
            mic.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
