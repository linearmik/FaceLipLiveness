# 립리딩 학습/평가 (로직은 src/lipreading/train.py)
# 사용: python scripts/train_lipreading.py                      # OLKAVS 프런트엔드, 화자 하나씩 빼서 평가 후 전체로 최종 학습
#       python scripts/train_lipreading.py --scratch            # 비교용: 사전학습 없이 무작위 초기화
#       python scripts/train_lipreading.py --no-audio           # 비교용: 음성 없이 영상만 (configs audio.enabled 무시)
#       python scripts/train_lipreading.py --epochs 2 --freeze-epochs 1   # 빠른 동작 확인
# 음성: data/raw/<화자>/<세션>/<이름>.wav 가 있으면 함께 쓴다 (--raw 로 위치 변경)
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.lipreading.train import train  # noqa: E402


def main() -> None:
    cfg = load_config("lipreading")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed"))
    ap.add_argument("--mode", choices=["loso", "speaker"], default=cfg["split"]["mode"])
    ap.add_argument("--epochs", type=int, default=cfg["train"]["epochs"])
    ap.add_argument("--freeze-epochs", type=int, default=cfg["train"]["freeze_epochs"])
    ap.add_argument("--input-size", type=int, default=cfg["input_size"])
    ap.add_argument("--device", default=cfg["train"]["device"])
    ap.add_argument("--scratch", action="store_true", help="OLKAVS 가중치 없이 무작위 초기화 (비교 기준)")
    ap.add_argument("--no-audio", action="store_true", help="음성 없이 영상만으로 학습 (비교 기준)")
    ap.add_argument("--raw", default=str(ROOT / "data/raw"), help="음성(.wav)이 있는 원본 녹화 폴더")
    args = ap.parse_args()

    cfg["split"]["mode"] = args.mode
    cfg["input_size"] = args.input_size
    cfg["train"].update(epochs=args.epochs, freeze_epochs=args.freeze_epochs, device=args.device)
    if args.scratch:
        cfg["train"]["freeze_epochs"] = 0  # 무작위 프런트엔드를 고정하면 의미가 없다
    if args.no_audio:
        cfg.setdefault("audio", {})["enabled"] = False
    train(cfg, data=args.data, pretrained=not args.scratch, raw=args.raw)


if __name__ == "__main__":
    main()
