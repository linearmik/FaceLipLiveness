# 립리딩 결과 그림/표 만들기 (로직은 src/lipreading/report.py)
# 사용: python scripts/plot_lipreading.py   -> results/lipreading_word/figures/ 에 PNG 와 summary.md
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lipreading.report import make_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/lipreading_word"))
    ap.add_argument("--probe", default=str(ROOT / "results/probe_frontend/probe.json"))
    ap.add_argument("--out", default=str(ROOT / "results/lipreading_word/figures"))
    args = ap.parse_args()
    made = make_report(args.results, args.probe, args.out)
    if not made:
        sys.exit(f"결과 파일이 없습니다: {args.results}/train_*.json, {args.probe}")
    for p in made:
        print(p)


if __name__ == "__main__":
    main()
