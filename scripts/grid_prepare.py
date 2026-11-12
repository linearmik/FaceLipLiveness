# GRID 영상에서 숫자 단어 구간만 잘라 .npz 로 저장 (sN 폴더만 있으면 구조 자유)
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.grid import cut_segment, digit_segments, index_files, parse_align  # noqa: E402
from src.preprocess import process_video, save_utterance  # noqa: E402
from src.preprocess.landmarker import FaceLandmarker  # noqa: E402

VIDEO_EXTS = {".mpg", ".mpeg", ".mp4", ".avi", ".mov"}


@contextmanager
def quiet_stderr():
    # MediaPipe C++ 경고가 진행 상황을 가려서 처리 중에만 stderr 를 끔
    sys.stderr.flush()
    saved = os.dup(2)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(ROOT / "data/grid"))
    ap.add_argument("--aligns", default=None, help="기본값: --videos 와 같은 폴더")
    ap.add_argument("--out", default=str(ROOT / "data/grid/processed"))
    ap.add_argument("--per-digit", type=int, default=10, help="화자당 숫자별 최대 개수")
    ap.add_argument("--speakers", default="", help="예: s1,s2,s3 (비우면 전체)")
    ap.add_argument("--margin", type=int, default=2, help="숫자 구간 앞뒤 여유 프레임")
    ap.add_argument("--min-valid", type=float, default=0.8)
    ap.add_argument("--model", default=str(ROOT / "models/face_landmarker.task"))
    args = ap.parse_args()

    videos = index_files(args.videos, VIDEO_EXTS)
    aligns = index_files(args.aligns or args.videos, {".align"})
    keys = sorted(set(videos) & set(aligns))
    if args.speakers:
        wanted = {f"G{int(s.strip().lstrip('sS')):02d}" for s in args.speakers.split(",")}
        keys = [k for k in keys if k[0] in wanted]
    if not keys:
        sys.exit(f"영상과 .align 이 짝지어진 파일이 없습니다. (영상 {len(videos)}개, align {len(aligns)}개)")

    by_spk: dict[str, list[str]] = {}
    for spk, stem in keys:
        by_spk.setdefault(spk, []).append(stem)
    print(f"화자 {len(by_spk)}명, 짝지어진 영상 {len(keys)}개")

    out_root = Path(args.out)
    for spk, stems in sorted(by_spk.items()):
        tic = time.time()
        count: Counter = Counter()
        for f in (out_root / spk).glob("digit_*.npz"):
            count[int(f.stem.split("_")[1])] += 1
        saved = low = broken = done = 0
        if all(count[d] >= args.per_digit for d in range(10)):
            stems = []
        with quiet_stderr():
            lmk = FaceLandmarker(args.model, video_mode=True) if stems else None
        for stem in stems:
            if all(count[d] >= args.per_digit for d in range(10)):
                break
            segs = [s for s in digit_segments(parse_align(aligns[(spk, stem)]))
                    if count[s[0]] < args.per_digit]
            dst_of = {d: out_root / spk / f"digit_{d}_{stem}.npz" for d, _, _ in segs}
            segs = [s for s in segs if not dst_of[s[0]].exists()]
            if not segs:
                continue
            try:
                with quiet_stderr():
                    full = process_video(videos[(spk, stem)], "digit", "", spk,
                                         meta={"dataset": "GRID", "source_id": stem}, landmarker=lmk)
            except Exception as e:
                print(f"  [fail] {spk}/{stem}: {e}")
                continue
            if full.num_frames < max(b for _, _, b in segs):  # GRID 일부 영상은 손상돼 짧게 읽힘
                broken += 1
                continue
            done += 1
            if done % 20 == 0:
                print(f"  {spk}: 영상 {done}개 처리, 저장 {saved}개", flush=True)
            for d, a, b in segs:
                seg = cut_segment(full, a, b, args.margin, label=str(d))
                if not seg.is_usable(args.min_valid):
                    low += 1
                    continue
                save_utterance(dst_of[d], seg)
                count[d] += 1
                saved += 1
        if lmk is not None:
            with quiet_stderr():
                lmk.close()
        per = " ".join(f"{d}:{count[d]}" for d in range(10))
        print(f"{spk}: +{saved} (얼굴 추적 부족 {low}, 손상 영상 {broken})  [{per}]  {time.time() - tic:.0f}s", flush=True)

    print(f"\n저장 위치: {out_root}")


if __name__ == "__main__":
    main()
