"""Fine-grained event extraction package (shot split, tracking, 8-fps Qwen3-VL events)."""
from app.events.shots import detect_shots_and_replays
from app.events.signals import (
    compute_frame_signals,
    detect_events_from_signals,
    run_measure_first_pipeline,
)
from app.events.tracker import track_people_in_shots
from app.events.extractor import extract_timed_events, merge_overlapping_events

__all__ = [
    "compute_frame_signals",
    "detect_events_from_signals",
    "detect_shots_and_replays",
    "extract_timed_events",
    "merge_overlapping_events",
    "run_measure_first_pipeline",
    "track_people_in_shots",
]
