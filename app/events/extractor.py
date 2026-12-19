"""High-FPS (8 fps) overlapping clip event extraction with Qwen3-VL and deterministic merging."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from app.config import resolve_media_binary
from app.llm.client import extract_json_payload
from app.schemas import ShotSegment, TimedEvent
from app.storage import JsonStore
from app.visual.vlm import Qwen3VLCaptioner

ClipSamplerFn = Callable[[str | Path, str | Path, float, float, float], List[Path]]
ClipEventQAFn = Callable[[List[Path], str], str]


def sample_clip_frames(
    video_path: str | Path,
    out_dir: str | Path,
    start_s: float,
    end_s: float,
    fps: float = 8.0,
) -> List[Path]:
    """Extract ~8 fps frames for a short 2-3s clip."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, end_s - start_s)
    pattern = str(dest / "ev_%04d.jpg")
    try:
        subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-ss",
                f"{max(0.0, start_s):.2f}",
                "-t",
                f"{dur:.2f}",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps:.2f},scale='if(gte(iw,ih),min(768,iw),-2)':'if(gt(ih,iw),min(768,ih),-2)'",
                "-q:v",
                "4",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []
    return sorted(dest.glob("ev_*.jpg"))


def merge_overlapping_events(
    events: List[TimedEvent],
    merge_gap_s: float = 1.0,
) -> List[TimedEvent]:
    """Merge duplicate/overlapping events with the same label+action+target across clip windows."""
    if not events:
        return []

    ordered = sorted(events, key=lambda e: (e.label.lower(), e.action.lower(), e.start, e.end))
    merged: List[TimedEvent] = []
    for ev in ordered:
        if (
            merged
            and merged[-1].label.lower() == ev.label.lower()
            and merged[-1].action.lower() == ev.action.lower()
            and (merged[-1].target or "").lower() == (ev.target or "").lower()
            and ev.start <= merged[-1].end + merge_gap_s
        ):
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "end": max(prev.end, ev.end),
                    "confidence": max(prev.confidence, ev.confidence),
                }
            )
        else:
            merged.append(ev)

    return [
        e.model_copy(update={"event_id": f"ev_{i:03d}"})
        for i, e in enumerate(sorted(merged, key=lambda x: (x.start, x.end)), start=1)
    ]


def extract_timed_events(
    video_id: str,
    video_path: str | Path,
    shots: List[ShotSegment],
    work_dir: str | Path,
    event_query: str = "hurdle contact or key athletic action",
    clip_len_s: float = 2.5,
    stride_s: float = 1.5,
    fps: float = 8.0,
    store: Optional[JsonStore] = None,
    clip_sampler: ClipSamplerFn = sample_clip_frames,
    clip_qa: Optional[ClipEventQAFn] = None,
) -> List[TimedEvent]:
    """Cut non-replay shots into overlapping 2-3s clips at ~8 fps, query Qwen3-VL, and merge events."""
    own_vlm: Optional[Qwen3VLCaptioner] = None
    if clip_qa is None:
        own_vlm = Qwen3VLCaptioner()
        qa_fn: ClipEventQAFn = own_vlm.answer_frames
    else:
        qa_fn = clip_qa

    raw_events: List[TimedEvent] = []
    clip_root = Path(work_dir) / f"{video_id}_event_clips"

    try:
        for shot in shots:
            if shot.is_replay:
                continue
            t = shot.start
            clip_idx = 0
            while t < shot.end:
                c_start = t
                c_end = min(shot.end, t + clip_len_s)
                c_dir = clip_root / f"{shot.shot_id}_{clip_idx:03d}"
                try:
                    frames = clip_sampler(video_path, c_dir, c_start, c_end, fps)
                    if frames:
                        prompt = (
                            f"Inspect these {len(frames)} frames ({c_start:.1f}s to {c_end:.1f}s) for: {event_query}.\n"
                            "Return ONLY valid JSON: "
                            '{"events": [{"label": "hurdle", "action": "contact", "target": "hurdle 4", "confidence": 0.9}]} '
                            'or {"events": []} if none occurred.'
                        )
                        raw = qa_fn(frames, prompt)
                        try:
                            parsed = extract_json_payload(raw)
                            for item in parsed.get("events", []):
                                lbl = str(item.get("label", "")).strip()
                                if not lbl:
                                    continue
                                raw_events.append(
                                    TimedEvent(
                                        video_id=video_id,
                                        start=c_start,
                                        end=c_end,
                                        event_id="tmp",
                                        label=lbl,
                                        action=str(item.get("action", "")).strip(),
                                        target=(str(item["target"]).strip() if item.get("target") else None),
                                        confidence=float(item.get("confidence", 0.8)),
                                        shot_id=shot.shot_id,
                                        is_replay=False,
                                    )
                                )
                        except (ValueError, TypeError, json.JSONDecodeError):
                            pass
                finally:
                    if c_dir.exists():
                        shutil.rmtree(c_dir, ignore_errors=True)

                if c_end >= shot.end:
                    break
                t += stride_s
                clip_idx += 1
    finally:
        if own_vlm is not None:
            own_vlm.unload()
        if clip_root.exists():
            shutil.rmtree(clip_root, ignore_errors=True)

    merged = merge_overlapping_events(raw_events)
    if store is not None:
        store.save("events", video_id, merged)
    return merged
