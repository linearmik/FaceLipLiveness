# AI Hub 한국어 립리딩 데이터 -> 문장별 입술 프레임 16장 흑백 (.npy) + manifest.csv (화자 ID 분류 학습용)
#
# 사용 예
#   python scripts/aihub_prepare.py --summary              # 영상은 안 읽고 화자/각도 분포만 집계
#   python scripts/aihub_prepare.py --limit 1 --preview    # 영상 1개만 처리 + 확인용 이미지 저장
#   python scripts/aihub_prepare.py --workers 8            # 전체 처리 (이미 처리한 영상은 자동으로 건너뜀)
#   python scripts/aihub_prepare.py --videos D:/aihub/원천데이터 --labels D:/aihub/라벨링데이터 --out D:/aihub/processed
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.speaker_id.aihub import run, summarize  # noqa: E402


def main() -> None:
    cfg = load_config("speaker_id")
    data, pre = cfg["data"], cfg["preprocess"]

    ap = argparse.ArgumentParser(description="AI Hub 립리딩 데이터 전처리 (기본값: configs/speaker_id.yaml)")
    ap.add_argument("--videos", default=str(ROOT / data["videos"]), help="원천데이터(.mp4) 루트 폴더")
    ap.add_argument("--labels", default=str(ROOT / data["labels"]), help="라벨링데이터(.json) 루트 폴더")
    ap.add_argument("--out", default=str(ROOT / data["out"]))
    ap.add_argument("--num-frames", type=int, default=pre["num_frames"])
    ap.add_argument("--size", type=int, default=pre["size"])
    ap.add_argument("--angles", default=",".join(pre["angles"] or []), help="예: A 또는 A,B (all = 전체)")
    ap.add_argument("--max-videos-per-speaker", type=int, default=pre["max_videos_per_speaker"])
    ap.add_argument("--save-mode", choices=["sentence", "video"], default=pre["save_mode"])
    ap.add_argument("--color", choices=["gray", "rgb"], default=pre["color"],
                    help="gray: 흑백 (16,96,96), 팀 전처리와 같은 형식 / rgb: 컬러 (16,96,96,3)")
    ap.add_argument("--box-order", choices=["yxyx", "xyxy"], default=pre["box_order"],
                    help="json 박스 값 순서 (AI Hub 는 yxyx)")
    ap.add_argument("--limit", type=int, default=0, help="처리할 영상 수 상한 (0 = 전체, 시험 실행용)")
    ap.add_argument("--workers", type=int, default=1,
                    help=f"동시에 처리할 영상 수 (이 컴퓨터 CPU 코어 {os.cpu_count()}개)")
    ap.add_argument("--preview", action="store_true", help="영상마다 첫 문장을 jpg 로 저장 (out/preview)")
    ap.add_argument("--summary", action="store_true", help="영상을 읽지 않고 화자/각도 분포만 집계")
    args = ap.parse_args()

    if args.summary:
        summarize(args.videos, args.labels, Path(args.out) / "summary.csv")
        return

    angles = None if args.angles.strip().lower() in ("", "all") else [a.strip() for a in args.angles.split(",")]
    res = run(args.videos, args.labels, args.out,
              num_frames=args.num_frames, size=args.size, angles=angles,
              max_videos_per_speaker=args.max_videos_per_speaker, limit=args.limit,
              save_mode=args.save_mode, workers=args.workers, preview=args.preview,
              box_order=args.box_order, color=args.color)
    if res["failed"]:
        print(f"실패 목록: {Path(args.out) / 'errors.csv'}")


# Windows 에서 병렬 처리(multiprocessing)를 쓰려면 반드시 이 구조가 필요함
if __name__ == "__main__":
    main()
