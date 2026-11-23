# 챌린지 발화를 숫자별 구간으로 자름 (숫자는 slot_sec 간격으로 하나씩 표시되므로 표시 시각으로 자를 수 있음)
from __future__ import annotations

import numpy as np

from src.common.types import Utterance


def split_challenge(utt: Utterance, digits: list[int], onsets: list[float], durations: list[float],
                    tail_sec: float = 0.5, delay_sec: float = 0.0) -> list[Utterance]:
    # 숫자 i 구간 = [표시 시각 i, 다음 숫자 표시 시각) + 반응 지연, 마지막은 표시 시간 + 꼬리
    if not (len(digits) == len(onsets) == len(durations)):
        raise ValueError("digits, onsets, durations 길이가 다릅니다.")
    T, fps = utt.num_frames, utt.fps
    out = []
    for i, d in enumerate(digits):
        end = onsets[i + 1] if i + 1 < len(onsets) else onsets[i] + durations[i] + tail_sec
        a = min(max(0, int(np.floor((onsets[i] + delay_sec) * fps + 1e-6))), T - 1)
        b = min(T, max(a + 1, int(np.floor((end + delay_sec) * fps + 1e-6))))
        meta = {k: v for k, v in utt.meta.items() if k not in ("prompt_onsets_sec", "prompt_durations_sec")}
        meta.update(prompt_onsets_sec=[0.0], prompt_durations_sec=[durations[i]], segment_index=i)
        out.append(Utterance(roi=utt.roi[a:b], lip_lm=utt.lip_lm[a:b], valid=utt.valid[a:b], utt_type="digit",
                             label=str(d), speaker_id=utt.speaker_id, fps=fps, meta=meta))
    return out
