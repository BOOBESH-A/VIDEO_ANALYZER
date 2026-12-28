"""Tier 1 every-frame SigLIP 2 / CLIP encoding, adaptive segmentation, and persistent-state counting."""
from __future__ import annotations

from typing import List, Tuple
import numpy as np

from app.schemas import ShotSegment, StructuredSegmentEvent


def detect_adaptive_segments(
    video_id: str,
    timestamps: List[float],
    embeddings: np.ndarray,
    motion_scores: List[float],
    shot_cuts: List[float],
    drift_threshold: float = 0.20,
    motion_peak_threshold: float = 0.08,
    min_seg_s: float = 1.5,
) -> List[Tuple[float, float, bool]]:
    """Split video at shot cuts, embedding drift, and motion peaks.

    Returns list of (start_s, end_s, is_active) where `is_active=True` gets 4-8 fps
    dense video-model analysis and `is_active=False` gets 1 fps.
    """
    if not timestamps:
        return []

    cut_times = {0.0, timestamps[-1]}
    for c in shot_cuts:
        if 0.0 < c < timestamps[-1]:
            cut_times.add(float(c))

    # Embedding drift: 1 - cosine_sim between consecutive normalized frame embeddings
    if embeddings.shape[0] == len(timestamps) and len(timestamps) > 1:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normed = embeddings / norms
        for i in range(1, len(timestamps)):
            drift = 1.0 - float(np.dot(normed[i - 1], normed[i]))
            if drift >= drift_threshold:
                cut_times.add(float(timestamps[i]))

    # Motion peaks
    for i, m in enumerate(motion_scores):
        if m >= motion_peak_threshold:
            cut_times.add(float(timestamps[i]))

    sorted_cuts = sorted(cut_times)
    merged_cuts = [sorted_cuts[0]]
    for t in sorted_cuts[1:]:
        if (t - merged_cuts[-1]) >= min_seg_s or t == sorted_cuts[-1]:
            merged_cuts.append(t)

    segments: List[Tuple[float, float, bool]] = []
    for i in range(len(merged_cuts) - 1):
        s, e = merged_cuts[i], merged_cuts[i + 1]
        if e <= s:
            continue
        seg_motion = [
            motion_scores[j]
            for j, ts in enumerate(timestamps)
            if (s <= ts < e or (e == timestamps[-1] and ts == e)) and j < len(motion_scores)
        ]
        peak_m = max(seg_motion) if seg_motion else 0.0
        is_active = peak_m >= motion_peak_threshold
        segments.append((s, e, is_active))

    return segments


def count_persistent_state_changes(
    events: List[StructuredSegmentEvent],
    target_outcome: str = "knocked down",
) -> List[StructuredSegmentEvent]:
    """Count persistent state changes (e.g. standing -> fallen hurdle), ignoring replays."""
    counted: List[StructuredSegmentEvent] = []
    seen_keys = set()
    needle = target_outcome.lower().strip()

    for ev in sorted(events, key=lambda x: (x.start, x.end)):
        if ev.is_replay:
            continue
        out_low = ev.outcome.lower()
        if needle not in out_low:
            continue
        key = (tuple(sorted(w.lower() for w in ev.who)), ev.what.lower(), out_low)
        # Deduplicate adjacent/same-state repeats within 1.5s
        if counted and key == seen_keys and (ev.start - counted[-1].end) <= 1.5:
            continue
        counted.append(ev)
        seen_keys = key  # type: ignore[assignment]

    return counted
