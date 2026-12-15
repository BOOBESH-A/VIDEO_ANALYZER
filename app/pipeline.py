"""End-to-end stage-wise, T4-safe, resumable MVCU pipeline orchestration."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.audio.service import (
    ExtractAudioFn,
    TranscribeFn,
    analyze_audio,
    extract_audio_wav,
    transcribe_wav,
    unload_whisper_models,
)
from app.config import Settings
from app.context.service import extract_video_context, unload_context_models
from app.explain.retriever import ensure_video_window_index
from app.explain.service import generate_group_explanation
from app.grouping.service import group_videos
from app.llm.client import LLMClient
from app.relations.service import EmbedderFn, SentenceTransformerEmbedder, detect_relationships
from app.schemas import (
    AudioSegment,
    Group,
    GroupExplanation,
    Relationship,
    Video,
    VideoContext,
    VideoStatus,
    VisualSegment,
)
from app.sequence.service import order_group_videos
from app.storage import JsonStore
from app.verify.service import unload_nli_models, verify_group_explanation
from app.visual.clip_index import (
    ClipImageEncoderFn,
    DenseSamplerFn,
    build_dense_clip_index,
    sample_dense_frames,
)
from app.visual.service import (
    CaptionFn,
    FrameSamplerFn,
    OcrFn,
    analyze_visual,
    run_ocr,
    unload_captioner,
)


def run_full_pipeline(
    store: JsonStore,
    work_dir: str | Path,
    video_ids: Optional[List[str]] = None,
    llm: Optional[LLMClient] = None,
    embedder: Optional[EmbedderFn] = None,
    audio_extractor: ExtractAudioFn = extract_audio_wav,
    audio_transcriber: TranscribeFn = transcribe_wav,
    frame_sampler: Optional[FrameSamplerFn] = None,
    frame_captioner: Optional[CaptionFn] = None,
    frame_ocr: OcrFn = run_ocr,
    build_clip_index: bool = True,
    clip_sampler: DenseSamplerFn = sample_dense_frames,
    clip_image_encoder: Optional[ClipImageEncoderFn] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    force_reexplain: bool = False,
) -> Dict[str, object]:
    """Run stages sequentially, freeing each heavy GPU model before loading the next.

    Every completed video stage, CLIP index, window index, and group explanation is
    cached on disk so Colab disconnects resume cleanly without redoing finished work.
    """
    def _report(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    cfg = Settings()
    client = llm or LLMClient()
    if llm is None:
        _report("Verifying LLM API key & per-task models")
        client.verify_models()

    own_embedder = embedder is None
    use_embedder = embedder or SentenceTransformerEmbedder()
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

    all_videos = store.list_videos()
    is_usable = lambda v: (
        v.status != VideoStatus.FAILED
        or (
            v.duration is not None
            and bool(v.path)
            and Path(v.path).exists()
            and (v.error or "").startswith(
                ("audio analysis failed:", "visual analysis failed:", "context analysis failed:")
            )
        )
    )
    if video_ids is not None:
        wanted = set(video_ids)
        target_videos = [v for v in all_videos if v.id in wanted and is_usable(v)]
    else:
        target_videos = [v for v in all_videos if is_usable(v)]

    for v in target_videos:
        if v.status == VideoStatus.FAILED:
            if (v.error or "").startswith("context analysis failed:"):
                v.status = VideoStatus.VISUAL_DONE
            elif (v.error or "").startswith("visual analysis failed:") and v.has_speech is not None:
                v.status = VideoStatus.AUDIO_DONE
            else:
                v.status = VideoStatus.UPLOADED
            v.error = None

    audio_by_video: Dict[str, List[AudioSegment]] = {}
    visual_by_video: Dict[str, List[VisualSegment]] = {}
    contexts: Dict[str, VideoContext] = {}
    videos_by_id: Dict[str, Video] = {}

    # Stage 1: Speech-to-Text across all pending videos, then unload Whisper from VRAM.
    active_after_audio: List[Video] = []
    try:
        for idx, video in enumerate(target_videos, start=1):
            if video.status in (VideoStatus.AUDIO_DONE, VideoStatus.VISUAL_DONE, VideoStatus.CONTEXT_DONE):
                _report(f"[Audio {idx}/{len(target_videos)}] Cached: {video.filename}")
                a_segs = store.load_list("audio", video.id, AudioSegment)
            else:
                _report(f"[Audio {idx}/{len(target_videos)}] Transcribing: {video.filename}")
                video, a_segs = analyze_audio(
                    video, store, work_path / "audio", extractor=audio_extractor, transcriber=audio_transcriber
                )
            if video.status != VideoStatus.FAILED:
                audio_by_video[video.id] = a_segs
                active_after_audio.append(video)
    finally:
        unload_whisper_models()

    # Stage 2a: Sparse frames (caption + OCR), then unload Qwen3-VL from VRAM.
    active_after_visual: List[Video] = []
    try:
        for idx, video in enumerate(active_after_audio, start=1):
            if video.status in (VideoStatus.VISUAL_DONE, VideoStatus.CONTEXT_DONE):
                _report(f"[Visual {idx}/{len(active_after_audio)}] Cached captions: {video.filename}")
                v_segs = store.load_list("visual", video.id, VisualSegment)
            else:
                _report(f"[Visual {idx}/{len(active_after_audio)}] Captioning & OCR: {video.filename}")
                video, v_segs = analyze_visual(
                    video,
                    store,
                    work_path / "visual",
                    llm=client,
                    sampler=frame_sampler,
                    captioner=frame_captioner,
                    ocr=frame_ocr,
                    build_clip_index=False,
                )
            if video.status != VideoStatus.FAILED:
                visual_by_video[video.id] = v_segs
                active_after_visual.append(video)
    finally:
        unload_captioner()

    # Stage 2b: Dense 1 fps CLIP index (embedded only) + change-triggered native-res OCR, then unload CLIP.
    if build_clip_index:
        for idx, video in enumerate(active_after_visual, start=1):
            _report(f"[CLIP 1fps + OCR {idx}/{len(active_after_visual)}] Indexing: {video.filename}")
            build_dense_clip_index(
                video_id=video.id,
                video_path=video.path,
                work_dir=work_path / "visual",
                store=store,
                duration=video.duration,
                fps=cfg.clip_fps,
                model_name=cfg.clip_model_name,
                sampler=clip_sampler,
                image_encoder=clip_image_encoder,
                run_dense_ocr=True,
            )

    for video in active_after_visual:
        dense_ocr = store.load_list("ocr", video.id, VisualSegment)
        if dense_ocr:
            visual_by_video[video.id] = visual_by_video[video.id] + dense_ocr

    # Stage 3: Map-reduce per-video context extraction, then unload KeyBERT/spaCy.
    try:
        for idx, video in enumerate(active_after_visual, start=1):
            cached_ctx = (
                store.load("context", video.id, VideoContext)
                if video.status == VideoStatus.CONTEXT_DONE
                else None
            )
            if cached_ctx is not None:
                _report(f"[Context {idx}/{len(active_after_visual)}] Cached: {video.filename}")
                ctx = cached_ctx
            else:
                _report(f"[Context {idx}/{len(active_after_visual)}] Summarizing: {video.filename}")
                ctx = extract_video_context(
                    video, audio_by_video[video.id], visual_by_video[video.id], store, llm=client
                )
            videos_by_id[video.id] = video
            contexts[video.id] = ctx
    finally:
        unload_context_models()

    # Stage 4: Persist per-video window FAISS indexes on Drive/store.
    active_ids = list(contexts.keys())
    for vid in active_ids:
        ensure_video_window_index(
            vid, audio_by_video[vid], visual_by_video[vid], store=store, embedder=use_embedder
        )

    # Stage 5: Relationships, Grouping, Sequence.
    _report(f"Detecting relationships across {len(active_ids)} video(s)")
    relationships: List[Relationship] = detect_relationships(
        list(contexts.values()),
        audio_by_video,
        visual_by_video,
        store=store,
        llm=client,
        embedder=use_embedder,
    )

    _report("Grouping related videos")
    groups: List[Group] = group_videos(
        active_ids, contexts, relationships, store=store, embedder=use_embedder
    )

    ordered_groups: List[Group] = []
    explanations: Dict[str, GroupExplanation] = {}
    try:
        for grp in groups:
            _report(f"Ordering, explaining & verifying group {grp.id}")
            ordered = order_group_videos(
                grp,
                videos_by_id,
                contexts,
                audio_by_video,
                visual_by_video,
                relationships,
                store=store,
                llm=client,
            )
            ordered_groups.append(ordered)

            cached_exp = None if force_reexplain else store.load("explanations", ordered.id, GroupExplanation)
            if cached_exp is not None:
                explanations[ordered.id] = cached_exp
                continue

            draft_exp = generate_group_explanation(
                ordered,
                contexts,
                audio_by_video,
                visual_by_video,
                store=None,
                llm=client,
                embedder=use_embedder,
            )
            verified_exp = verify_group_explanation(
                ordered,
                draft_exp,
                contexts,
                audio_by_video,
                visual_by_video,
                store=store,
                llm=client,
                embedder=use_embedder,
            )
            explanations[ordered.id] = verified_exp
    finally:
        unload_nli_models()
        if own_embedder and hasattr(use_embedder, "unload"):
            use_embedder.unload()

    _report("Completed")
    return {
        "videos": list(videos_by_id.values()),
        "relationships": relationships,
        "groups": ordered_groups,
        "explanations": explanations,
        "llm_calls": dict(client.call_counts),
        "total_llm_calls": client.total_calls(),
        "cache_hits": client.cache_hits,
    }
