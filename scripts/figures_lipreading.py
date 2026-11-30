# 보고서용 립리딩 그림 (로직은 src/lipreading/figures.py)
#   - 숫자 발화 입술 ROI 29프레임 몽타주 + 입 벌림 곡선 -> results/lipreading/figures/montage_digit<d>.png
#   - 모델 구조도 (입력 -> 3D-CNN -> ResNet-18 -> BiGRU -> 숫자 10개) -> results/lipreading/figures/architecture.png
# 사용: python scripts/figures_lipreading.py                       # data/processed 에서 digit_3 발화를 찾아 사용
#       python scripts/figures_lipreading.py --webcam              # 지금 웹캠으로 '삼' 한 번 녹화해서 사용
#       python scripts/figures_lipreading.py --npz data/processed/S001/<세션>/digit_3_r1.npz
#       python scripts/figures_lipreading.py --arch-only           # 구조도만
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.data import build_index  # noqa: E402
from src.lipreading.figures import plot_architecture, plot_clip_montage  # noqa: E402


def from_processed(data: str, digit: int):
    from src.preprocess.io import load_utterance

    for r in build_index(data, utt_type="digit"):
        if r.label == str(digit):
            utt = load_utterance(r.path)
            if utt.is_usable(0.8):
                print(f"사용 발화: {r.path}")
                return utt
    return None


def from_webcam(digit: int, cam: int, slot: float):
    # 숫자 하나를 1초 띄워 녹화 (record_session 의 digit 녹화와 같은 방식) -> 전처리
    import cv2

    sys.path.insert(0, str(ROOT / "scripts"))
    from webcam_lipreading import KOREAN_DIGITS, draw, record, save_video

    from src.preprocess import process_video

    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        sys.exit("웹캠을 열 수 없습니다.")
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                sys.exit("웹캠 프레임을 읽지 못했습니다.")
            cv2.imshow("lipreading", draw(f, "", [f"space: '{KOREAN_DIGITS[digit]}' 녹화 · q: 취소"]))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                sys.exit(0)
            if key == ord(" "):
                break
        frames, ts, onsets, _ = record(cap, [digit], slot, 1.0, 1.0)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    with tempfile.TemporaryDirectory() as d:   # 영상은 남기지 않는다
        path = Path(d) / f"digit_{digit}.mp4"
        save_video(path, frames, ts)
        meta = {"prompt_onsets_sec": onsets, "prompt_durations_sec": [slot]}
        return process_video(path, "digit", str(digit), "webcam", meta, model_path=ROOT / "models/face_landmarker.task")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--digit", type=int, default=3)
    ap.add_argument("--npz", default="")
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--arch-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results/lipreading/figures"))
    args = ap.parse_args()

    cfg = load_config("lipreading")
    out = Path(args.out)
    print(plot_architecture(cfg, out / "architecture.png"))
    if args.arch_only:
        return
    if args.webcam:
        utt = from_webcam(args.digit, args.cam, 1.0)
    elif args.npz:
        from src.preprocess.io import load_utterance

        utt = load_utterance(args.npz)
    else:
        utt = from_processed(args.data, args.digit)
    if utt is None:
        sys.exit(f"digit_{args.digit} 발화가 없습니다: {args.data} (--webcam 으로 바로 녹화할 수 있어요)")
    print(f"얼굴 추적 {utt.valid_ratio:.0%}")
    print(plot_clip_montage(utt, args.digit, cfg, out / f"montage_digit{args.digit}.png"))


if __name__ == "__main__":
    main()
