import json

import numpy as np

from src.lipreading.report import make_report, summary_markdown


def fake_eval(acc_digit: float) -> dict:
    cm = np.diag([8] * 10) + np.eye(10, k=1, dtype=int) * 2
    cm[1, 2] += 4
    return {"n": int(cm.sum()), "acc": float(np.trace(cm) / cm.sum()), "confusion": cm.tolist(),
            "per_digit": {str(d): acc_digit for d in range(10)}, "confusing_pairs": [[1, 2]]}


def test_make_report_writes_figures_and_summary(tmp_path):
    hist = [{"epoch": e, "loss": 2.0 / e, "frontend": "frozen" if e < 3 else "train"} for e in range(1, 6)]
    (tmp_path / "train_olkavs.json").write_text(json.dumps({"eval": fake_eval(0.8), "history": hist}))
    (tmp_path / "train_scratch.json").write_text(json.dumps({"eval": fake_eval(0.5), "history": hist}))
    e = fake_eval(0.6)
    probe = {"96": {"n": e["n"], "linear_acc": 0.6, "linear_per_digit": e["per_digit"], "linear_confusion": e["confusion"]}}
    (tmp_path / "probe.json").write_text(json.dumps(probe))
    made = {p.name for p in make_report(tmp_path, tmp_path / "probe.json", tmp_path / "fig")}
    assert {"confusion_olkavs.png", "confusion_scratch.png", "confusion_probe.png", "per_digit.png",
            "history.png", "summary.md"} <= made


def test_make_report_without_results_makes_nothing(tmp_path):
    assert make_report(tmp_path, tmp_path / "none.json", tmp_path / "fig") == []


def test_summary_lists_confusing_pairs_in_korean():
    md = summary_markdown({"olkavs": {"eval": fake_eval(0.8)}})
    assert "일/이" in md and "| 1 일 | 80% |" in md
