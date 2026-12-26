"""Convert SAM 2 masks & CoTracker3 point tracks into numeric signals and detect events in code."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple

from app.events.cotracker import FramePoints, PointTrackerFn, run_cotracker3
from app.events.motion import estimate_camera_motion_series
from app.events.sam2_tracker import (
    FrameMasks,
    NativeFrame,
    Sam2RunnerFn,
    decode_native_frames,
    run_sam2_streaming,
)
from app.schemas import FrameSignal, TimedEvent
from app.storage import JsonStore


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _mask_overlap(m1: Optional[object], m2: Optional[object]) -> float:
    if m1 is None or m2 is None:
        return 0.0
    import numpy as np

    a = np.asarray(m1, dtype=bool)
    b = np.asarray(m2, dtype=bool)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    denom = max(1, min(int(a.sum()), int(b.sum())))
    return float(inter / denom)


def compute_frame_signals(
    video_id: str,
    frames: List[NativeFrame],
    masks_per_frame: List[FrameMasks],
    points_per_frame: List[FramePoints],
    camera_shifts: Optional[List[Tuple[float, float]]] = None,
) -> List[FrameSignal]:
    """Compute camera-compensated foot-to-bar distance, leg-bar overlap, bar displacement, and leg speed."""
    signals: List[FrameSignal] = []
    prev_bar: Optional[Tuple[float, float]] = None
    prev_foot: Optional[Tuple[float, float]] = None
    prev_ts: Optional[float] = None

    for idx, (f_idx, ts, _) in enumerate(frames):
        masks = masks_per_frame[idx] if idx < len(masks_per_frame) else {}
        pts = points_per_frame[idx] if idx < len(points_per_frame) else {}
        cam_dx, cam_dy = camera_shifts[idx] if (camera_shifts and idx < len(camera_shifts)) else (0.0, 0.0)

        foot_pt = pts.get("foot")
        bar_pt = pts.get("hurdle_bar")
        foot_bar_dist = _dist(foot_pt, bar_pt) if (foot_pt and bar_pt) else None
        overlap = _mask_overlap(masks.get("leg"), masks.get("hurdle_bar"))

        if bar_pt and prev_bar:
            bar_disp = math.hypot((bar_pt[0] - prev_bar[0]) - cam_dx, (bar_pt[1] - prev_bar[1]) - cam_dy)
        else:
            bar_disp = 0.0

        dt = (ts - prev_ts) if (prev_ts is not None and ts > prev_ts) else 0.0
        if foot_pt and prev_foot and dt > 0.0:
            leg_spd = math.hypot((foot_pt[0] - prev_foot[0]) - cam_dx, (foot_pt[1] - prev_foot[1]) - cam_dy) / dt
        else:
            leg_spd = 0.0

        signals.append(
            FrameSignal(
                video_id=video_id,
                frame_idx=f_idx,
                timestamp=round(ts, 4),
                foot_to_bar_dist=round(foot_bar_dist, 3) if foot_bar_dist is not None else None,
                leg_bar_overlap=round(overlap, 4),
                bar_displacement=round(bar_disp, 3),
                leg_speed=round(leg_spd, 3),
            )
        )
        if bar_pt is not None:
            prev_bar = bar_pt
        if foot_pt is not None:
            prev_foot = foot_pt
        prev_ts = ts

    return signals


def detect_events_from_signals(
    video_id: str,
    signals: List[FrameSignal],
    overlap_thresh: float = 0.05,
    dist_thresh_px: float = 25.0,
    bar_move_thresh_px: float = 4.0,
    takeoff_speed_thresh: float = 350.0,
    merge_gap_s: float = 0.35,
) -> List[TimedEvent]:
    """Detect contact/knock and takeoff events from threshold crossings and peaks in numeric signals."""
    raw: List[TimedEvent] = []
    for s in signals:
        is_contact = s.leg_bar_overlap >= overlap_thresh or (
            s.foot_to_bar_dist is not None
            and s.foot_to_bar_dist <= dist_thresh_px
            and s.bar_displacement >= bar_move_thresh_px
        )
        if is_contact:
            raw.append(
                TimedEvent(
                    video_id=video_id,
                    start=s.timestamp,
                    end=s.timestamp,
                    event_id="tmp",
                    label="hurdle",
                    action="contact",
                    confidence=0.9,
                    frame_idx=s.frame_idx,
                )
            )
        elif s.leg_speed >= takeoff_speed_thresh:
            raw.append(
                TimedEvent(
                    video_id=video_id,
                    start=s.timestamp,
                    end=s.timestamp,
                    event_id="tmp",
                    label="athlete",
                    action="takeoff",
                    confidence=0.85,
                    frame_idx=s.frame_idx,
                )
            )

    merged: List[TimedEvent] = []
    for ev in raw:
        if (
            merged
            and merged[-1].label == ev.label
            and merged[-1].action == ev.action
            and ev.start <= merged[-1].end + merge_gap_s
        ):
            merged[-1] = merged[-1].model_copy(update={"end": max(merged[-1].end, ev.end)})
        else:
            merged.append(ev)

    return [ev.model_copy(update={"event_id": f"ev_{i:03d}"}) for i, ev in enumerate(merged, start=1)]


def run_measure_first_pipeline(
    video_id: str,
    video_path: str | Path,
    work_dir: str | Path,
    seed_points: Dict[str, Tuple[float, float]],
    store: Optional[JsonStore] = None,
    decoder=decode_native_frames,
    sam2_runner: Sam2RunnerFn = run_sam2_streaming,
    point_tracker: PointTrackerFn = run_cotracker3,
    cleanup_frames: bool = True,
) -> Tuple[List[FrameSignal], List[TimedEvent]]:
    """Measure first (native FPS -> SAM 2 masks -> CoTracker3 points -> numeric signals -> events)."""
    frame_dir = Path(work_dir) / f"{video_id}_native"
    try:
        _, frames = decoder(video_path, frame_dir)
        cam_shifts = estimate_camera_motion_series(frames)
        masks = sam2_runner(frames, seed_points)
        points = point_tracker(frames, seed_points)
        signals = compute_frame_signals(video_id, frames, masks, points, camera_shifts=cam_shifts)
        events = detect_events_from_signals(video_id, signals)
        if store is not None:
            store.save("signals", video_id, signals)
            store.save("events", video_id, events)
        return signals, events
    finally:
        if cleanup_frames and frame_dir.exists():
            shutil.rmtree(frame_dir, ignore_errors=True)
