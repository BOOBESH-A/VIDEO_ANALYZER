"""Cross-video evidence retrieval and unified explanation package."""
from app.explain.retriever import IndexedSegment, SegmentIndex, ensure_video_window_index
from app.explain.service import generate_group_explanation, render_explanation_text

__all__ = [
    "IndexedSegment",
    "SegmentIndex",
    "ensure_video_window_index",
    "generate_group_explanation",
    "render_explanation_text",
]

