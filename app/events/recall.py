"""Phase 2: Perception Recall for overlay rosters and two-pass event extraction."""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Tuple


def _fuzzy_ratio(a: str, b: str) -> float:
    try:
        from rapidfuzz import fuzz  # type: ignore
        return float(fuzz.ratio(a.lower().strip(), b.lower().strip())) / 100.0
    except Exception:
        return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def union_roster_rows(
    frame_rows: List[Tuple[str, List[Dict[str, Any]]]],
    similarity_threshold: float = 0.85,
) -> List[Dict[str, Any]]:
    """Union roster rows across multiple frames (start/mid/end), keeping all variants and source frames."""
    merged: List[Dict[str, Any]] = []
    for frame_id, rows in frame_rows:
        for row in rows:
            name = str(row.get("name", "")).strip()
            if not name:
                continue
            lane = row.get("lane")
            matched = None
            for existing in merged:
                if _fuzzy_ratio(existing["name"], name) >= similarity_threshold:
                    matched = existing
                    break
            if matched is None:
                merged.append({
                    "name": name,
                    "lane": lane,
                    "variants": [{"name": name, "lane": lane, "source_frame": frame_id}],
                    "source_frames": [frame_id],
                })
            else:
                matched["variants"].append({"name": name, "lane": lane, "source_frame": frame_id})
                if frame_id not in matched["source_frames"]:
                    matched["source_frames"].append(frame_id)
                if matched.get("lane") is None and lane is not None:
                    matched["lane"] = lane
    return merged


def check_roster_completeness(
    merged_rows: List[Dict[str, Any]],
    expected_row_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Check extracted row count against expected count and detect lane number gaps."""
    lanes = sorted({int(r["lane"]) for r in merged_rows if r.get("lane") is not None and str(r["lane"]).isdigit()})
    missing_lanes: List[int] = []
    if lanes:
        for l in range(1, max(lanes) + 1):
            if l not in lanes:
                missing_lanes.append(l)

    count_mismatch = expected_row_count is not None and len(merged_rows) != expected_row_count
    return {
        "extracted_count": len(merged_rows),
        "expected_count": expected_row_count,
        "count_mismatch": count_mismatch,
        "missing_lanes": missing_lanes,
        "needs_high_res_crop": bool(count_mismatch or missing_lanes),
    }


def build_hurdle_checklist_prompt(num_hurdles: int = 10) -> str:
    """Prompt listing each hurdle individually and allowing explicit 'none visible'."""
    items = "\n".join(f"- Hurdle {i}: cleared | hit | knocked_over | none_visible" for i in range(1, num_hurdles + 1))
    return (
        "Inspect the clip carefully. First state how many hurdles are visible in the clip.\n"
        "Then report each hurdle individually (use 'none_visible' if not in frame):\n"
        f"{items}\n"
        "Return JSON with visible_hurdle_count and events."
    )


def merge_event_passes(
    pass_a_events: List[Dict[str, Any]],
    pass_b_events: List[Dict[str, Any]],
    time_tolerance_s: float = 1.5,
) -> Dict[str, Any]:
    """Union events from two passes, recording agreement count as confidence without deleting rows."""
    passes_log: List[Dict[str, Any]] = []
    for ev in pass_a_events:
        passes_log.append({**ev, "pass_id": "pass_a"})
    for ev in pass_b_events:
        passes_log.append({**ev, "pass_id": "pass_b"})

    union_events: List[Dict[str, Any]] = []
    used_b = set()
    for ev_a in pass_a_events:
        matched_b = None
        for idx_b, ev_b in enumerate(pass_b_events):
            if idx_b in used_b:
                continue
            if (
                ev_a.get("event_type") == ev_b.get("event_type")
                and abs(float(ev_a.get("start_s", 0)) - float(ev_b.get("start_s", 0))) <= time_tolerance_s
            ):
                matched_b = ev_b
                used_b.add(idx_b)
                break
        agreed = 2 if matched_b is not None else 1
        union_events.append({
            **ev_a,
            "passes_agreed": agreed,
            "confidence": 1.0 if agreed == 2 else 0.5,
            "is_replay": bool(ev_a.get("is_replay", False)),
        })

    for idx_b, ev_b in enumerate(pass_b_events):
        if idx_b not in used_b:
            union_events.append({
                **ev_b,
                "passes_agreed": 1,
                "confidence": 0.5,
                "is_replay": bool(ev_b.get("is_replay", False)),
            })

    return {
        "passes": passes_log,
        "events": union_events,
    }
