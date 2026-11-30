# ④ 립리딩 결과 그림/표: 학습 결과(results/lipreading_word/train_*.json)와 probe 결과(results/probe_frontend/probe.json)를 읽어
# 혼동행렬, 클래스(단어 + 그 외)별 정확도 비교, 학습 곡선 PNG 와 요약 표(markdown)를 만든다
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.challenge.vocab import load_roman, load_vocab
from src.lipreading.evaluate import confusing_pairs

# 클래스 번호 순서: 단어 0~7, 마지막 "그 외"
KOREAN = [w for _, w in sorted(load_vocab()[0].items())] + ["그 외"]   # summary.md (보고서 본문 표)
ROMAN = [w for _, w in sorted(load_roman().items())] + ["other"]       # 그림 (영어)

# 색: 카테고리 슬롯 순서 고정 (모델 비교 순서가 바뀌어도 같은 모델은 같은 색)
SERIES_COLOR = {"olkavs": "#2a78d6", "scratch": "#eb6834", "probe": "#1baf7a", "olkavs_av": "#eda100"}
ORDER = ("probe", "scratch", "olkavs", "olkavs_av")   # 그림/표 순서 (색은 모델에 고정, 순서와 무관)
SERIES_NAME = {"olkavs": "OLKAVS 사전학습 + 미세조정", "scratch": "사전학습 없음", "probe": "OLKAVS 고정 + 선형 (probe)",
               "olkavs_av": "OLKAVS 영상+음성"}
SERIES_LABEL = {"olkavs": "OLKAVS pretrained + fine-tuned", "scratch": "From scratch",
                "probe": "OLKAVS frozen + linear probe", "olkavs_av": "OLKAVS audio-visual"}   # 그림 범례 (영어)
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
KOREAN_FONTS = ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR"]


def load_results(results_dir: str | Path, probe_path: str | Path | None = None) -> dict[str, dict]:
    # {"olkavs": 학습 결과, "scratch": ..., "probe": probe 결과(가장 좋은 입력 크기의 선형 결과)}
    out = {}
    for tag in ("olkavs", "scratch", "olkavs_av"):
        p = Path(results_dir) / f"train_{tag}.json"
        if p.exists():
            out[tag] = json.loads(p.read_text(encoding="utf-8"))
    if probe_path and Path(probe_path).exists():
        probe = json.loads(Path(probe_path).read_text(encoding="utf-8"))
        if probe:
            size, best = max(probe.items(), key=lambda kv: kv[1]["linear_acc"])
            out["probe"] = {"eval": {"acc": best["linear_acc"], "n": best["n"], "confusion": best["linear_confusion"],
                                     "per_class": {int(k): v for k, v in best["linear_per_class"].items()},
                                     "confusing_pairs": confusing_pairs(best["linear_confusion"])},
                            "input_size": int(size), "split_by": best.get("split_by")}
    return out


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in KOREAN_FONTS if f in have), None)
    plt.rcParams.update({
        "font.family": font or "sans-serif", "axes.unicode_minus": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "savefig.dpi": 160, "savefig.bbox": "tight",
    })
    if font is None:
        print("[warn] 한글 폰트가 없어 글자가 깨질 수 있습니다 (Colab: apt-get install fonts-nanum).")
    return plt


def plot_confusion(cm, title: str, path: Path) -> None:
    # 행 정규화(실제 클래스별 비율), 칸 안에는 개수. 대각선 밖이 진할수록 혼동이 크다
    plt = _setup()
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(cm)
    rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(cm)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(rate, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="#ffffff" if rate[i, j] > 0.5 else INK)
    ax.set_xticks(range(n), [ROMAN[c] for c in range(n)], rotation=45, ha="right")
    ax.set_yticks(range(n), [ROMAN[c] for c in range(n)])
    ax.set_xlabel("Predicted word")
    ax.set_ylabel("True word")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Fraction of true word", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    fig.savefig(path)
    plt.close(fig)


def plot_per_class(results: dict[str, dict], path: Path) -> None:
    # 클래스(단어 + 그 외)별 정확도, 모델별 막대 묶음 + 우연 수준 기준선
    plt = _setup()
    tags = [t for t in ORDER if t in results and "eval" in results[t]]
    if not tags:
        return
    n = len(ROMAN)
    chance = 100 / n
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    w = 0.8 / len(tags)
    for k, tag in enumerate(tags):
        pc = {int(c): v for c, v in results[tag]["eval"]["per_class"].items()}
        xs = [c + (k - (len(tags) - 1) / 2) * w for c in range(n)]
        ax.bar(xs, [pc.get(c, 0) * 100 for c in range(n)], width=w - 0.04, color=SERIES_COLOR[tag],
               label=f"{SERIES_LABEL[tag]} ({results[tag]['eval']['acc']:.0%})", zorder=2)
    ax.axhline(chance, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(n - 0.15, chance + 2, f"Chance\n{chance:.0f}%", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(-0.6, n + 0.2)
    ax.set_xticks(range(n), [ROMAN[c] for c in range(n)], rotation=30, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18), ncol=len(tags), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def plot_history(results: dict[str, dict], path: Path) -> None:
    # 최종 모델 학습 손실. 점선 = 프런트엔드를 풀기 시작한 epoch
    plt = _setup()
    tags = [t for t in ("olkavs", "olkavs_av", "scratch") if results.get(t, {}).get("history")]
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for tag in tags:
        h = results[tag]["history"]
        ep = [r["epoch"] for r in h]
        ax.plot(ep, [r["loss"] for r in h], color=SERIES_COLOR[tag], lw=2, label=SERIES_LABEL[tag])
        unfrozen = [r["epoch"] for r in h if r.get("frontend") == "train"]
        if tag == "olkavs" and unfrozen and unfrozen[0] > 1:
            ax.axvline(unfrozen[0] - 0.5, color=INK2, lw=1, ls=(0, (4, 3)))
            ax.text(unfrozen[0] - 0.3, ax.get_ylim()[1], "Front-end unfrozen", fontsize=8, color=INK2, va="top")
    ax.set_xlabel("epoch")
    ax.set_ylabel("Training loss")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def summary_markdown(results: dict[str, dict]) -> str:
    # 보고서에 붙일 표: 모델별 정확도, "그 외" 오류율, 혼동 쌍 후보
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    lines = ["| 모델 | 정확도 | 단어 정확도 | 그 외→단어 | 단어→그 외 | 평가 클립 수 | 혼동 쌍 후보 |",
             "|---|---|---|---|---|---|---|"]
    for tag in ORDER:
        e = results.get(tag, {}).get("eval")
        if not e:
            continue
        pairs = ", ".join(f"{KOREAN[a]}/{KOREAN[b]}" for a, b in e.get("confusing_pairs", [])) or "-"
        lines.append(f"| {SERIES_NAME[tag]} | {e['acc']:.1%} | {pct(e.get('word_acc'))} | {pct(e.get('other_as_word'))} "
                     f"| {pct(e.get('word_as_other'))} | {e['n']} | {pairs} |")
    lines += ["", "| 단어 | " + " | ".join(SERIES_NAME[t] for t in ORDER if t in results) + " |",
              "|---|" + "---|" * sum(t in results for t in ORDER)]
    for c in range(len(KOREAN)):
        row = []
        for t in ORDER:
            if t in results:
                pc = {int(k): v for k, v in results[t].get("eval", {}).get("per_class", {}).items()}
                row.append(f"{pc[c]:.0%}" if c in pc else "-")
        lines.append(f"| {c} {KOREAN[c]} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def make_report(results_dir: str | Path, probe_path: str | Path | None, out_dir: str | Path) -> list[Path]:
    results = load_results(results_dir, probe_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for tag, r in results.items():
        if r.get("eval", {}).get("confusion"):
            p = out / f"confusion_{tag}.png"
            plot_confusion(r["eval"]["confusion"], f"Confusion matrix: {SERIES_LABEL[tag]} (accuracy {r['eval']['acc']:.1%})", p)
            made.append(p)
    for fn, name in ((plot_per_class, "per_class.png"), (plot_history, "history.png")):
        fn(results, out / name)
        if (out / name).exists():
            made.append(out / name)
    if results:
        (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8")
        made.append(out / "summary.md")
    return made
