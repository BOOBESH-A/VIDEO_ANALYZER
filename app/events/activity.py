"""Domain-agnostic 8-fps activity map (frame differencing) to gate dense VLM calls."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from app.visual.ocr import frame_gray_thumb


def compute_activity_segments(
    frames_with_ts: List[Tuple[float, Path]],
    activity_threshold: float = 0.03,
    min_active_s: float = 1.5,
) -> List[Tuple[float, float, bool]]:
    """Score per-second motion energy from 8-fps frames and return (start, end, is_active)."""
    if not frames_with_ts:
        return []

    sec_scores: dict[int, list[float]] = {}
    prev_thumb: Optional[np.ndarray] = None
    for ts, path in frames_with_ts:
        thumb = frame_gray_thumb(path)
        diff = float(np.mean(np.abs(thumb - prev_thumb))) if (thumb is not None and prev_thumb is not None) else 0.0
        prev_thumb = thumb
        sec_scores.setdefault(int(ts), []).append(diff)

    secs = sorted(sec_scores.keys())
    if not secs:
        return []

    segments: List[Tuple[float, float, bool]] = []
    cur_start = float(secs[0])
    cur_active = (max(sec_scores[secs[0]]) >= activity_threshold)

    for s in secs[1:]:
        is_act = max(sec_scores[s]) >= activity_threshold
        if is_act != cur_active and (float(s) - cur_start) >= min_active_s:
            segments.append((cur_start, float(s), cur_active))
            cur_start = float(s)
            cur_active = is_act

    segments.append((cur_start, float(secs[-1] + 1), cur_active))
    return segments
