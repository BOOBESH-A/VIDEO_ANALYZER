"""Plan A Steps 2-3: Segment & caption with entity table, then extract fixed-form structured events."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, List, Optional

from app.chat.service import extract_window_frames
from app.llm.client import extract_json_payload
from app.schemas import StructuredSegmentEvent, VideoEntityTable
from app.storage import JsonStore
from app.visual.vlm import Qwen3VLCaptioner

SegmentQAFn = Callable[[List[Path], str], str]


def segment_and_extract_events(
    video_id: str,
    video_path: str | Path,
    duration: float,
    entity_table: VideoEntityTable,
    work_dir: str | Path,
    store: Optional[JsonStore] = None,
    segment_len_s: float = 4.0,
    frame_sampler=extract_window_frames,
    segment_qa: Optional[SegmentQAFn] = None,
) -> List[StructuredSegmentEvent]:
    """Split video into short segments, caption using the entity table, and fill structured events."""
    own_vlm: Optional[Qwen3VLCaptioner] = None
    if segment_qa is None:
        own_vlm = Qwen3VLCaptioner()
        qa_fn: SegmentQAFn = own_vlm.answer_frames
    else:
        qa_fn = segment_qa

    entity_hint = ", ".join(
        f"{e.name}" + (f" ({e.lane})" if e.lane else "") + (f" [{e.country}]" if e.country else "")
        for e in entity_table.entities
    ) or "none"

    events: List[StructuredSegmentEvent] = []
    seg_root = Path(work_dir) / f"{video_id}_plan_a"

    try:
        t = 0.0
        idx = 0
        while t < duration:
            s = t
            e = min(duration, t + segment_len_s)
            if e <= s:
                break
            s_dir = seg_root / f"seg_{idx:03d}"
            try:
                frames = frame_sampler(video_path, s_dir, s, e, 2.0, 8)
                paths = [p for _, _, p in frames]
                if paths:
                    prompt = (
                        f"Known entities in this video: {entity_hint}.\n"
                        f"Describe segment {s:.1f}s-{e:.1f}s and fill the fixed JSON form:\n"
                        '{"description": "...", "who": ["Name"], "what": "action", '
                        '"outcome": "cleared|knocked down|fell|...", "camera_angle": "track|side|close-up", "is_replay": false}'
                    )
                    raw = qa_fn(paths, prompt)
                    try:
                        parsed = extract_json_payload(raw)
                        events.append(
                            StructuredSegmentEvent(
                                video_id=video_id,
                                start=s,
                                end=e,
                                description=str(parsed.get("description", "")).strip(),
                                who=[str(w).strip() for w in parsed.get("who", []) if str(w).strip()],
                                what=str(parsed.get("what", "")).strip(),
                                outcome=str(parsed.get("outcome", "")).strip(),
                                camera_angle=str(parsed.get("camera_angle", "")).strip(),
                                is_replay=bool(parsed.get("is_replay", False)),
                            )
                        )
                    except (ValueError, TypeError, json.JSONDecodeError):
                        pass
            finally:
                if s_dir.exists():
                    shutil.rmtree(s_dir, ignore_errors=True)
            t = e
            idx += 1
    finally:
        if own_vlm is not None:
            own_vlm.unload()
        if seg_root.exists():
            shutil.rmtree(seg_root, ignore_errors=True)

    if store is not None:
        store.save("plan_a_events", video_id, events)
    return events
