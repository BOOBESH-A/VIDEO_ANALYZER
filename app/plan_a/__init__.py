"""Plan A (Multi-Video): Facts layer -> Segment & Caption -> Structured Events -> Cross-Video Linking."""
from app.plan_a.adaptive import count_persistent_state_changes, detect_adaptive_segments
from app.plan_a.cross_video import link_across_videos
from app.plan_a.events import segment_and_extract_events
from app.plan_a.facts import build_entity_table

__all__ = [
    "build_entity_table",
    "count_persistent_state_changes",
    "detect_adaptive_segments",
    "link_across_videos",
    "segment_and_extract_events",
]
