# 모델 학습 진입점: python scripts/train.py lipreading|face
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["lipreading", "face"])
    args = ap.parse_args()
    importlib.import_module(f"src.{args.model}.train").train()


if __name__ == "__main__":
    main()
