"""Visual frame sampling, local/optional-VLM captioning, OCR, and dense CLIP index package."""
from app.visual.clip_index import (
    ClipFrameIndex,
    CLIPViTEmbedder,
    build_dense_clip_index,
    sample_dense_frames,
    search_clip_frames,
)
from app.visual.service import (
    VisualError,
    analyze_visual,
    check_vlm_startup,
    deduplicate_frames,
    local_caption_frame,
    make_vlm_captioner,
    run_ocr,
    sample_scene_frames,
    unload_captioner,
)
from app.visual.vlm import Qwen3VLCaptioner

__all__ = [
    "ClipFrameIndex",
    "CLIPViTEmbedder",
    "Qwen3VLCaptioner",
    "VisualError",
    "analyze_visual",
    "build_dense_clip_index",
    "check_vlm_startup",
    "deduplicate_frames",
    "local_caption_frame",
    "make_vlm_captioner",
    "run_ocr",
    "sample_dense_frames",
    "sample_scene_frames",
    "search_clip_frames",
    "unload_captioner",
]
