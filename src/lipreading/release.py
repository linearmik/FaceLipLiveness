# ④ 립리딩 가중치 배포: 비공개 저장소의 GitHub Releases (태그 lipreading-v1, v2, ...)
# 릴리스마다 체크포인트(.pt)와 평가 결과(lipreading_metrics.json)를 함께 올린다
# GitHub CLI(gh) 가 필요하다: winget install GitHub.cli -> gh auth login (저장소 접근 권한이 있는 계정)
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from src.common.config import ROOT

METRICS_NAME = "lipreading_metrics.json"


def gh_available() -> bool:
    return shutil.which("gh") is not None


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    if not gh_available():
        raise RuntimeError("GitHub CLI(gh)가 없습니다. 설치: winget install GitHub.cli, 로그인: gh auth login")
    return subprocess.run(["gh", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=check)


def tag_number(tag: str, prefix: str) -> int | None:
    m = re.fullmatch(re.escape(prefix) + r"(\d+)", tag)
    return int(m.group(1)) if m else None


def next_tag(tags: list[str], prefix: str) -> str:
    nums = [n for n in (tag_number(t, prefix) for t in tags) if n is not None]
    return f"{prefix}{max(nums, default=0) + 1}"


def latest_tag(tags: list[str], prefix: str) -> str | None:
    nums = [(n, t) for t in tags if (n := tag_number(t, prefix)) is not None]
    return max(nums)[1] if nums else None


def list_tags() -> list[str]:
    out = _gh("release", "list", "--limit", "200", "--json", "tagName").stdout
    return [r["tagName"] for r in json.loads(out or "[]")]


def download(tag: str, dest: str | Path, patterns: list[str]) -> list[Path]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    args = ["release", "download", tag, "--dir", str(dest), "--clobber"]
    for p in patterns:
        args += ["--pattern", p]
    _gh(*args)
    return [dest / p for p in patterns if (dest / p).exists()]


def previous_release(prefix: str, dest: str | Path, checkpoint_name: str) -> tuple[str, dict, Path | None] | None:
    # 가장 최근 릴리스의 (태그, 평가 결과, 체크포인트 경로). 릴리스가 없으면 None
    tag = latest_tag(list_tags(), prefix)
    if tag is None:
        return None
    files = download(tag, dest, [METRICS_NAME, checkpoint_name])
    metrics = json.loads((Path(dest) / METRICS_NAME).read_text(encoding="utf-8")) if Path(dest, METRICS_NAME).exists() else {}
    ckpt = Path(dest) / checkpoint_name
    return tag, metrics, ckpt if ckpt in files else None


def publish(tag: str, files: list[Path], notes: str) -> str:
    # 새 릴리스를 만들고 파일을 올린다. 반환: 릴리스 URL
    out = _gh("release", "create", tag, *[str(f) for f in files], "--title", tag, "--notes", notes)
    return out.stdout.strip()
