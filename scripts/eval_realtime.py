# 실시간 데모 평가: realtime_auth.py --actual 로 모은 감사로그 -> 항목별 본인 거부율, 타인 통과율, 점수 분포
# 녹화로 정한 임계값(configs/thresholds.yaml)이 실시간에서도 맞는지 확인하는 용도
# 사용: python scripts/eval_realtime.py                       # 전체
#       python scripts/eval_realtime.py --since 2026-12-08 --out results/realtime_eval.md
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.challenge.vocab import load_vocab  # noqa: E402
from src.common.config import load_thresholds  # noqa: E402
from src.fusion import reason_text  # noqa: E402

# (이름, 감사로그 컬럼, 임계값 이름) - 임계값 이상이면 통과
ITEMS = [("얼굴", "face_sim", "face_thr"), ("얼굴 최소", "face_min", "face_min_thr"),
         ("립리딩", "challenge_score", "challenge_thr"), ("목소리", "personal_score", "personal_thr"),
         ("입-소리 동기", "sync_score", "sync_thr"), ("융합 점수", "fused_score", None)]
MIN_TRIALS = 10


def load_rows(db: Path, since: float = 0.0) -> list[dict]:
    if not db.exists():
        sys.exit(f"감사로그가 없습니다: {db}")
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        cols = {r[1] for r in con.execute("PRAGMA table_info(audit_log)")}
        if "actual_user" not in cols:
            sys.exit("평가용 기록이 없습니다. realtime_auth.py 를 --actual 과 함께 실행해 주세요.")
        rows = con.execute("SELECT * FROM audit_log WHERE actual_user IS NOT NULL AND ts >= ? ORDER BY ts",
                           (since,)).fetchall()
    return [dict(r) for r in rows]


def rate(k: int, n: int) -> str:
    return "-" if n == 0 else f"{k / n:.0%} ({k}/{n})"


def stats(v: list[float]) -> str:
    return "-" if not v else f"{np.mean(v):.2f} [{min(v):.2f} ~ {max(v):.2f}]"


def item_table(gen: list[dict], imp: list[dict], thr) -> list[str]:
    out = ["| 항목 | 기준 | 본인 거부율 | 타인 통과율 | 본인 평균 [최소 ~ 최대] | 타인 평균 [최소 ~ 최대] | 본인/타인 구분 |",
           "|---|---|---|---|---|---|---|"]
    for name, col, tname in ITEMS:
        g = [r[col] for r in gen if r.get(col) is not None]
        i = [r[col] for r in imp if r.get(col) is not None]
        t = getattr(thr, tname) if tname else None
        frr = rate(sum(x < t for x in g), len(g)) if t is not None else "-"
        far = rate(sum(x >= t for x in i), len(i)) if t is not None else "-"
        if g and i:
            gap = f"갈림 ({max(i):.2f} ~ {min(g):.2f} 사이)" if min(g) > max(i) else "겹침"
        else:
            gap = "-"
        out.append(f"| {name} | {'-' if t is None else f'{t:.2f}'} | {frr} | {far} | {stats(g)} | {stats(i)} | {gap} |")
    return out


def _ints(v: str | None) -> list[int]:
    return [int(x) for x in v.split(",")] if v else []


def word_name(w: int, words: dict[int, str]) -> str:
    return "?" if w < 0 else words.get(w, "그 외")


def lip_tables(gen: list[dict], words: dict[int, str]) -> list[str]:
    # 본인 시도의 립리딩을 단어별, 순서별로: 특정 단어만 틀리는지, 몇 번째 단어(타이밍)에서 틀리는지
    trials = []
    for r in gen:
        ws, pred = _ints(r.get("challenge_words")), _ints(r.get("challenge_pred"))
        probs = [float(x) for x in (r.get("challenge_word_probs") or "").split(",") if x]
        if ws and len(ws) == len(pred) == len(probs):
            trials += [(i, w, p, pr) for i, (w, p, pr) in enumerate(zip(ws, pred, probs))]
    if not trials:
        return ["", "## 립리딩 단어별 (본인)", "", "단어별 기록이 없습니다 (이 기능 추가 전 기록)."]
    out = ["", "## 립리딩 단어별 (본인)", "", f"단어 {len(trials)}개 기준. 정답 확률은 챌린지 점수(기하평균)에 들어가는 값", "",
           "| 단어 | 나온 횟수 | 맞힘 | 정답 확률 평균 | 잘못 인식한 단어 |", "|---|---|---|---|---|"]
    for w in sorted({w for _, w, _, _ in trials}):
        t = [(p, pr) for _, ww, p, pr in trials if ww == w]
        wrong = Counter(word_name(p, words) for p, _ in t if p != w)
        out.append(f"| {word_name(w, words)} | {len(t)} | {rate(sum(p == w for p, _ in t), len(t))} | "
                   f"{np.mean([pr for _, pr in t]):.2f} | {', '.join(f'{k} {n}' for k, n in wrong.most_common()) or '-'} |")
    out += ["", "| 순서 | 맞힘 | 정답 확률 평균 |", "|---|---|---|"]
    for i in sorted({i for i, _, _, _ in trials}):
        t = [(w, p, pr) for ii, w, p, pr in trials if ii == i]
        out.append(f"| {i + 1}번째 | {rate(sum(p == w for w, p, _ in t), len(t))} | {np.mean([pr for _, _, pr in t]):.2f} |")
    methods = Counter(r.get("challenge_method") for r in gen if r.get("challenge_method"))
    if methods.get("mar"):
        out += ["", f"⚠️ MAR 규칙으로 판정한 시도가 {methods['mar']}번 있습니다 (립리딩 가중치를 못 찾음)"]
    return out


def report(rows: list[dict], thr) -> str:
    gen = [r for r in rows if r["actual_user"] == r["user_id"]]
    imp = [r for r in rows if r["actual_user"] != r["user_id"]]
    lines = [f"# 실시간 데모 평가 ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- 시도: 본인 {len(gen)}번, 타인 {len(imp)}번 (사람 {len({r['actual_user'] for r in rows})}명)",
             f"- 최종 판정: 본인 거부율 {rate(sum(not r['accepted'] for r in gen), len(gen))}, "
             f"타인 통과율 {rate(sum(bool(r['accepted']) for r in imp), len(imp))}"]
    if len(gen) < MIN_TRIALS or len(imp) < MIN_TRIALS:
        lines.append(f"- ⚠️ 본인, 타인 시도가 각각 {MIN_TRIALS}번 미만이라 비율이 크게 흔들릴 수 있습니다")
    lines += ["", "## 항목별 (임계값: configs/thresholds.yaml)", "",
              "얼굴에서 거부되면 뒤 항목은 기록되지 않아 항목마다 시도 수가 다를 수 있습니다.", ""]
    lines += item_table(gen, imp, thr)

    def reasons(rs: list[dict]) -> list[str]:
        c = Counter(x for r in rs for x in (r["reasons"] or "").split(",") if x)
        return [f"| {reason_text(k)} (`{k}`) | {n} |" for k, n in c.most_common()] or ["| - | 0 |"]
    lines += ["", "## 본인 거부 사유 (한 번에 여러 개 가능)", "", "| 사유 | 횟수 |", "|---|---|"]
    lines += reasons([r for r in gen if not r["accepted"]])
    lines += lip_tables(gen, load_vocab()[0])
    lines += ["", "## 사람별", "", "| 실제 사람 | 시도한 ID | 시도 | 통과 |", "|---|---|---|---|"]
    per = Counter((r["actual_user"], r["user_id"]) for r in rows)
    ok = Counter((r["actual_user"], r["user_id"]) for r in rows if r["accepted"])
    for (a, u), n in sorted(per.items()):
        lines.append(f"| {a} | {u}{' (본인)' if a == u else ''} | {n} | {ok[(a, u)]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data/enrolled/audit.sqlite"))
    ap.add_argument("--since", default=None, help="이 날짜(YYYY-MM-DD) 이후 기록만")
    ap.add_argument("--out", default=None, help="결과를 마크다운 파일로도 저장 (예: results/realtime_eval.md)")
    args = ap.parse_args()
    since = datetime.strptime(args.since, "%Y-%m-%d").timestamp() if args.since else 0.0
    rows = load_rows(Path(args.db), since)
    if not rows:
        sys.exit("평가용 기록이 없습니다. realtime_auth.py 를 --actual 과 함께 실행해 주세요.")
    text = report(rows, load_thresholds())
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
