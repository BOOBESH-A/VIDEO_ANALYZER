"""Fine-grained event extraction package (shot split, tracking, 8-fps Qwen3-VL events)."""
from app.events.motion import estimate_camera_motion_series, estimate_camera_shift
from app.events.shots import detect_shots_and_replays
from app.events.signals import (
    compute_frame_signals,
    detect_events_from_signals,
    run_measure_first_pipeline,
)
from app.events.spotter import (
    EventFeedbackLabel,
    TemporalEventSpotter,
    extract_peak_candidates,
    record_event_feedback,
    suggest_frames_to_label,
    verify_event_candidates,
)
from app.events.tracker import track_people_in_shots
from app.events.extractor import extract_timed_events, merge_overlapping_events

__all__ = [
    "EventFeedbackLabel",
    "TemporalEventSpotter",
    "compute_frame_signals",
    "detect_events_from_signals",
    "detect_shots_and_replays",
    "estimate_camera_motion_series",
    "estimate_camera_shift",
    "extract_peak_candidates",
    "extract_timed_events",
    "merge_overlapping_events",
    "record_event_feedback",
    "run_measure_first_pipeline",
    "suggest_frames_to_label",
    "track_people_in_shots",
    "verify_event_candidates",
]
