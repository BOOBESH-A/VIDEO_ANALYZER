"""Fine-grained event extraction package (shot split, tracking, 8-fps Qwen3-VL events)."""
from app.events.shots import detect_shots_and_replays
from app.events.tracker import track_people_in_shots
from app.events.extractor import extract_timed_events, merge_overlapping_events

__all__ = [
    "detect_shots_and_replays",
    "extract_timed_events",
    "merge_overlapping_events",
    "track_people_in_shots",
]
