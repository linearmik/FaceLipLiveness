# ④ 보고서용 그림: 단어 발화의 입술 ROI 클립 몽타주, 립리딩 모델 구조도
# 몽타주는 학습과 똑같이 자른 clip_frames 장(clip_indices + 최상위 delay_sec)을 보여 주고, 아래에 입 벌림(MAR) 곡선을 붙인다
# 구조도의 출력 크기·파라미터 수는 실제 모델에 입력을 흘려 측정한 값이다
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.types import Utterance
from src.lipreading.inputs import clip_indices
from src.lipreading.mar import mar_series
from src.lipreading.report import GRID, INK, INK2, ROMAN, SERIES_COLOR, SURFACE, _setup


def plot_clip_montage(utt: Utterance, word: int, cfg: dict, path: str | Path, cols: int = 10) -> Path:
    plt = _setup()
    n = cfg["clip_frames"]
    delay = int(round(cfg.get("delay_sec", 0.0) * utt.fps))
    idx = clip_indices(utt, n, delay)
    onset = (utt.meta.get("prompt_onsets_sec") or [0.0])[0]   # 단어가 화면에 뜬 시각
    t = idx / utt.fps - onset
    rows = int(np.ceil(n / cols))

    fig = plt.figure(figsize=(cols * 1.05, rows * 1.2 + 1.9))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1] * rows + [1.5], hspace=0.35, wspace=0.06)
    for k in range(rows * cols):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        ax.axis("off")
        if k >= n:
            continue
        ax.imshow(utt.roi[idx[k]], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{t[k]:+.2f}s", fontsize=7, color=INK2, pad=2)
        if not utt.valid[idx[k]]:   # 얼굴 추적 실패 프레임 (앞뒤 프레임으로 채운 것)
            ax.add_patch(plt.Rectangle((0, 0), 95, 95, fill=False, ec="#e34948", lw=1.5))

    ax = fig.add_subplot(gs[rows, :])
    mar = mar_series(utt.lip_lm, utt.valid)
    ax.plot(t, mar[idx], color=SERIES_COLOR["olkavs"], lw=2, marker="o", ms=3)
    if t[0] <= 0 <= t[-1]:   # 클립이 단어 표시 이전부터 시작할 때만 표시 시각을 긋는다
        ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(0, ax.get_ylim()[1], " word shown", fontsize=8, color=INK2, va="top")
    ax.set_xlim(t[0] - 0.02, t[-1] + 0.02)
    ax.set_xlabel("Time after the word is shown (s)")
    ax.set_ylabel("Mouth aspect ratio")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.tick_params(length=0)
    fig.suptitle(f"Lip ROI, {n} frames of the Korean word '{ROMAN[word]}' ({word})  ·  25 fps, speaker {utt.speaker_id}",
                 x=0.125, ha="left", fontsize=12, color=INK)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def measure_layers(cfg: dict) -> list[dict]:
    # 실제 모델에 (1, 3, T, S, S) [+ (1, 1, N) 음성] 을 흘려 단계별 출력 크기와 파라미터 수를 잰다
    # 각 상자: col(왼쪽부터 칸), row(0 영상 줄, 1 음성 줄, 0.5 가운데)
    import torch

    from src.lipreading.model import build_model

    m = build_model(cfg, pretrained=False).eval()
    f, T, S = m.frontend, cfg["clip_frames"], cfg["input_size"]
    count = lambda *mods: sum(p.numel() for mod in mods for p in mod.parameters())
    av = m.uses_audio
    with torch.no_grad():
        x = torch.zeros(1, 3, T, S, S)
        a = f.conv1(x)
        y = a.permute(0, 2, 1, 3, 4).flatten(end_dim=1)
        stages = []
        for name in ("conv2", "conv3", "conv4", "conv5"):
            y = getattr(f, name)(y)
            stages.append(tuple(y.shape[1:]))
        feat = f(x)
        if av:
            n = int(round(T / 25 * 14400))
            wav = torch.zeros(1, 1, n)
            af = m.audio_frontend
            ac1 = af.conv1(wav)
            afeat = af(wav)
            h, _ = m.gru(torch.cat([feat, feat.new_zeros(1, T, m.audio_dim)], dim=-1))
        else:
            h, _ = m.gru(feat)
    b = cfg["backend"]
    mid = 0.5 if av else 0
    boxes = [
        {"name": "Video", "sub": f"lip ROI, {T} frames (25 fps)\ngray → 3 channels\nstandardized",
         "shape": f"3 × {T} × {S} × {S}", "params": None, "kind": "io", "col": 0, "row": 0},
        {"name": "3D-CNN", "sub": "Conv3d 5×7×7 (time × space)\nBN · ReLU · MaxPool",
         "shape": f"64 × {T} × {a.shape[-2]} × {a.shape[-1]}", "params": count(f.conv1), "kind": "pre", "col": 1, "row": 0},
        {"name": "2D ResNet-18", "sub": "applied per frame\n" + " → ".join(str(s[0]) for s in stages)
         + " ch\nglobal average pooling", "shape": f"{T} × {feat.shape[-1]}",
         "params": count(f.conv2, f.conv3, f.conv4, f.conv5), "kind": "pre", "col": 2, "row": 0},
    ]
    col = 3
    if av:
        boxes += [
            {"name": "Audio", "sub": f"raw waveform, mono\n14.4 kHz, same {T / 25:.2f} s\nstandardized",
             "shape": f"1 × {n}", "params": None, "kind": "io", "col": 0, "row": 1},
            {"name": "1D-CNN", "sub": "Conv1d k=79, stride 3\nBN · ReLU", "shape": f"64 × {ac1.shape[-1]}",
             "params": count(af.conv1), "kind": "pre_a", "col": 1, "row": 1},
            {"name": "1D ResNet-18", "sub": "64 → 128 → 256 → 512 ch\naverage pooling → 30 fps",
             "shape": f"{afeat.shape[1]} × {afeat.shape[2]}", "params": count(af.conv2, af.conv3, af.conv4, af.conv5),
             "kind": "pre_a", "col": 2, "row": 1},
            {"name": "Fusion", "sub": "audio resampled\n30 → 25 fps\nconcatenate", "shape": f"{T} × {feat.shape[-1] + m.audio_dim}",
             "params": None, "kind": "op", "col": 3, "row": mid},
        ]
        col = 4
    boxes += [
        {"name": "BiGRU", "sub": f"{b['layers']} layers, hidden {b['hidden']}\n× 2 directions\nmotion over time",
         "shape": f"{T} × {h.shape[-1]}", "params": count(m.gru), "kind": "new", "col": col, "row": mid},
        {"name": "Classifier", "sub": "temporal mean → Dropout\n→ Linear", "shape": f"{cfg['num_classes']}",
         "params": count(m.head), "kind": "new", "col": col + 1, "row": mid},
        {"name": "Words", "sub": f"{cfg['num_classes'] - 1} challenge words + other\nchallenge score = geometric\nmean of target probs",
         "shape": f"{cfg['num_classes']} classes", "params": None, "kind": "io", "col": col + 2, "row": mid},
    ]
    return boxes


def _fmt_params(n: int | None) -> str:
    if n is None:
        return ""
    return f"{n / 1e6:.1f}M params" if n >= 1e6 else f"{n / 1e3:.0f}K params"


def plot_architecture(cfg: dict, path: str | Path) -> Path:
    plt = _setup()
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    boxes = measure_layers(cfg)
    av = any(B["row"] == 1 for B in boxes)
    fill = {"io": "#f1f0ec", "pre": "#dbe9fb", "pre_a": "#fbecc8", "new": "#fde3d6", "op": "#f1f0ec"}
    edge = {"io": "#b7b5ae", "pre": SERIES_COLOR["olkavs"], "pre_a": "#c98500", "new": SERIES_COLOR["scratch"],
            "op": INK2}
    w, h, gap, vgap = 2.0, 2.3, 0.55, 0.9
    ncol = max(B["col"] for B in boxes) + 1
    row_y = lambda r: r * (h + vgap)
    fig, ax = plt.subplots(figsize=(ncol * (w + gap) * 0.95, 4.2 if not av else 7.4))
    pos = {}
    for B in boxes:
        x, y = B["col"] * (w + gap), row_y(B["row"])
        pos[B["name"]] = (x, y)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill[B["kind"]], ec=edge[B["kind"]], lw=1.5,
                                    ls="--" if B["kind"] == "op" else "-"))
        ax.text(x + w / 2, y + h - 0.28, B["name"], ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(x + w / 2, y + h - 0.95, B["sub"], ha="center", va="center", fontsize=7.5, color=INK2, linespacing=1.4)
        ax.text(x + w / 2, y + 0.55, B["shape"], ha="center", va="center", fontsize=8.5, color=INK)
        ax.text(x + w / 2, y + 0.2, _fmt_params(B["params"]), ha="center", va="center", fontsize=7.5, color=INK2)

    def arrow(src: str, dst: str) -> None:
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        ax.add_patch(FancyArrowPatch((x0 + w + 0.06, y0 + h / 2), (x1 - 0.06, y1 + h / 2), arrowstyle="-|>",
                                     mutation_scale=12, color=INK2, lw=1.2))

    chain = [B["name"] for B in boxes if B["row"] == 0]
    for a_, b_ in zip(chain, chain[1:]):
        arrow(a_, b_)
    tail = [B["name"] for B in boxes if B["row"] not in (0, 1)] if av else []
    if av:
        audio = [B["name"] for B in boxes if B["row"] == 1]
        for a_, b_ in zip(audio, audio[1:]):
            arrow(a_, b_)
        arrow(chain[-1], "Fusion")
        arrow(audio[-1], "Fusion")
        for a_, b_ in zip(tail, tail[1:]):
            arrow(a_, b_)

    def bracket(x0: float, x1: float, y: float, text: str, color: str) -> None:
        ax.plot([x0, x0, x1, x1], [y + 0.15, y + 0.3, y + 0.3, y + 0.15], color=color, lw=1.2)
        ax.text((x0 + x1) / 2, y + 0.42, text, ha="center", fontsize=9, color=INK2)

    top_v = row_y(0) + h
    if av:
        bracket(1 * (w + gap), 2 * (w + gap) + w, row_y(1) + h, "Audio front-end (pretrained on Korean OLKAVS audio-visual)",
                "#c98500")
        ax.text(1.5 * (w + gap) + w / 2, -0.45, "Visual front-end (pretrained on Korean OLKAVS lip reading)",
                ha="center", fontsize=9, color=INK2)
        ax.plot([1 * (w + gap), 1 * (w + gap), 2 * (w + gap) + w, 2 * (w + gap) + w], [-0.15, -0.3, -0.3, -0.15],
                color=SERIES_COLOR["olkavs"], lw=1.2)
    else:
        bracket(1 * (w + gap), 2 * (w + gap) + w, top_v, "Visual front-end (pretrained on Korean OLKAVS)",
                SERIES_COLOR["olkavs"])
    handles = [Patch(fc=fill["pre"], ec=edge["pre"], label="Pretrained (visual), fine-tuned at a low learning rate")]
    if av:
        handles.append(Patch(fc=fill["pre_a"], ec=edge["pre_a"], label="Pretrained (audio), fine-tuned at a low learning rate"))
    handles.append(Patch(fc=fill["new"], ec=edge["new"], label="Trained from scratch on our word data"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0 if not av else -0.01),
              ncol=len(handles) if not av else 2, frameon=False, fontsize=9)
    ax.set_xlim(-0.1, ncol * (w + gap) - gap + 0.1)
    ax.set_ylim(-0.7 if av else -0.1, row_y(1 if av else 0) + h + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
