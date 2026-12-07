# 배포된 립리딩 가중치 받기 (GitHub Releases lipreading-v*, 비공개 저장소라 gh 로그인 필요)
# 받은 파일: models/lipreading/<체크포인트> + lipreading_metrics.json (버전과 평가 결과)
# 사용: python scripts/fetch_lipreading_model.py              # 최신 버전
#       python scripts/fetch_lipreading_model.py --tag lipreading-v1   # 특정 버전 (되돌릴 때)
# 필요: GitHub CLI (winget install GitHub.cli -> gh auth login)
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.lipreading import release  # noqa: E402
from src.lipreading.retrain import checkpoint_name, retrain_rules  # noqa: E402


def main() -> None:
    cfg = load_config("lipreading")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="받을 버전 (기본: 최신)")
    ap.add_argument("--dest", default=str(ROOT / "models/lipreading"))
    args = ap.parse_args()

    if not release.gh_available():
        sys.exit("GitHub CLI(gh)가 필요합니다: winget install GitHub.cli -> gh auth login")
    tag = args.tag or release.latest_tag(release.list_tags(), retrain_rules(cfg)["release_prefix"])
    if tag is None:
        sys.exit("배포된 립리딩 가중치가 없습니다.")
    name = checkpoint_name(cfg)
    files = release.download(tag, args.dest, [name, release.METRICS_NAME])
    print(f"{tag} 받음: " + ", ".join(str(f) for f in files))
    m_path = Path(args.dest) / release.METRICS_NAME
    if m_path.exists():
        m = json.loads(m_path.read_text(encoding="utf-8"))
        loso = m.get("loso", {})
        fmt = lambda v: "-" if v is None else f"{v:.1%}"
        print(f"학습 화자 {m.get('speakers')} | 처음 보는 사람 기준 챌린지 통과 {fmt(loso.get('genuine_pass'))}, "
              f"다른 단어 챌린지 통과 {fmt(loso.get('wrong_pass'))}")


if __name__ == "__main__":
    main()
