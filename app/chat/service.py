"""Evidence-grounded multi-video chatbot with per-video quota, follow-up rewrite,
Look Closer (1-2 fps Qwen3-VL inspection), Deep Search (1 fps full sweep), and optional NLI verification.
"""
from __future__ import annotations

import hashlib
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from app.chat.fusion import classify_query_weights, fused_retrieve
from app.config import resolve_media_binary, settings
from app.explain.retriever import IndexedSegment, SegmentIndex, build_window_entries
from app.llm.client import LLMClient
from app.relations.service import EmbedderFn, SentenceTransformerEmbedder
from app.schemas import (
    AudioSegment,
    ChatRequest,
    ChatResponse,
    ChatTurn,
    Claim,
    Group,
    Source,
    TimedEvent,
    Video,
    VisualSegment,
)
from app.storage import JsonStore
from app.verify.service import LocalNLIFn, _judge_claim, local_nli_score, unload_nli_models
from app.visual.clip_index import (
    ClipTextEncoderFn,
    DenseSamplerFn,
    sample_dense_frames,
    search_clip_frames,
)
from app.visual.vlm import Qwen3VLCaptioner

MISSING_EVIDENCE_REPLY = "I couldn't find that in the videos."

_TS_HMS_RE = re.compile(r"\b([0-9]{1,2}):([0-5][0-9]):([0-5][0-9])\b")
_TS_MS_RE = re.compile(r"\b([0-9]{1,3}):([0-5][0-9])\b")
_TS_SEC_RE = re.compile(r"\b(?:at|around|near)\s+([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)\b", re.IGNORECASE)
_EVENT_ROUTE_RE = re.compile(
    r"\b(how many|count|total|number of|did\s+\w+\s+hit|did\s+\w+\s+fall|which\s+hurdle|what\s+events?)\b",
    re.IGNORECASE,
)


def classify_chat_route(question: str) -> str:
    """Route counting / 'did it happen' questions to 'events', others to 'retrieval'."""
    return "events" if _EVENT_ROUTE_RE.search(question) else "retrieval"

WindowFrameSamplerFn = Callable[[str | Path, str | Path, float, float, float, int], List[Tuple[float, float, Path]]]
FrameQAFn = Callable[[List[Path], str], str]


class _ChatDraftClaim(BaseModel):
    text: str = Field(min_length=1)
    ref_ids: List[str] = Field(min_length=1)


class _ChatDraftAnswer(BaseModel):
    found_answer: bool = True
    claims: List[_ChatDraftClaim] = Field(default_factory=list)


class _LookCloserCacheRecord(BaseModel):
    cache_key: str
    segments: List[VisualSegment] = Field(default_factory=list)


def extract_candidate_timestamps(question: str) -> List[float]:
    """Parse explicit timestamps like '1:02:30', '2:30', or 'at 45s' from a user query."""
    hits: List[float] = []
    scrubbed = question
    for m in _TS_HMS_RE.finditer(scrubbed):
        h, mn, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hits.append(float(h * 3600 + mn * 60 + s))
    scrubbed = _TS_HMS_RE.sub(" ", scrubbed)

    for m in _TS_MS_RE.finditer(scrubbed):
        mn, s = int(m.group(1)), int(m.group(2))
        hits.append(float(mn * 60 + s))

    for m in _TS_SEC_RE.finditer(question):
        hits.append(float(m.group(1)))

    # Deduplicate nearby timestamps within 2 seconds.
    deduped: List[float] = []
    for t in hits:
        if not any(abs(t - prev) < 2.0 for prev in deduped):
            deduped.append(t)
    return deduped


def rewrite_followup_question(
    question: str,
    history: List[ChatTurn],
    llm: LLMClient,
) -> str:
    """Rewrite a follow-up question into a standalone question using recent conversation turns."""
    if not history:
        return question.strip()

    recent = history[-6:]
    hist_text = "\n".join(f"{t.role.upper()}: {t.content}" for t in recent)
    prompt = (
        "Conversation history:\n"
        f"{hist_text}\n\n"
        f"Latest user question: {question}\n\n"
        "Rewrite the latest question as a concise, standalone question preserving all entities, "
        "commands, and timestamps referenced earlier. Return ONLY the rewritten question."
    )
    rewritten = llm.complete_text(
        prompt,
        system_prompt="Rewrite follow-up questions into standalone search queries without answering them.",
        role="chat_rewrite",
    )
    return rewritten.strip() or question.strip()


def _resolve_scope_videos(
    scope: str,
    scope_id: Optional[str],
    store: JsonStore,
) -> List[Video]:
    videos = [v for v in store.list_videos() if v.status != "failed"]
    by_id = {v.id: v for v in videos}
    if scope == "video":
        if not scope_id or scope_id not in by_id:
            return []
        return [by_id[scope_id]]
    if scope == "group":
        if not scope_id:
            return []
        grp = store.load("groups", scope_id, Group)
        if grp is None:
            return []
        order = grp.order or grp.video_ids
        return [by_id[vid] for vid in order if vid in by_id]
    return videos


def _load_scope_index(
    video_ids: List[str],
    store: JsonStore,
    embedder: EmbedderFn,
) -> SegmentIndex:
    """Load persisted audio/visual windows into a combined SegmentIndex for the scope."""
    audio_map: Dict[str, List[AudioSegment]] = {}
    visual_map: Dict[str, List[VisualSegment]] = {}
    for vid in video_ids:
        audio_map[vid] = store.load_list("audio", vid, AudioSegment)
        visual_map[vid] = store.load_list("visual", vid, VisualSegment)
    return SegmentIndex.from_group_segments(video_ids, audio_map, visual_map, embedder=embedder)


def _retrieve_with_per_video_quota(
    index: SegmentIndex,
    video_ids: List[str],
    query: str,
    top_k: int = 8,
) -> List[Tuple[IndexedSegment, float]]:
    """Retrieve top 5-8 windows with a per-video quota so one video never crowds out others."""
    if not video_ids or not index.all_segments():
        return []

    k = max(1, top_k)
    n_vids = len(video_ids)
    quota = max(1, math.ceil(k / n_vids)) if n_vids > 1 else k

    chosen: Dict[str, Tuple[IndexedSegment, float]] = {}
    # Pass 1: Reserve top hits per video up to `quota`.
    for vid in video_ids:
        per_vid_hits = index.search(query, top_k=quota, video_ids={vid})
        for seg, score in per_vid_hits:
            chosen.setdefault(seg.ref_id, (seg, score))

    # Pass 2: Fill remaining budget (or trim evenly) by global similarity.
    if len(chosen) < k:
        for seg, score in index.search(query, top_k=k * 2):
            if seg.ref_id not in chosen:
                chosen[seg.ref_id] = (seg, score)
            if len(chosen) >= k:
                break

    if len(chosen) > k:
        # Keep top-1 per video first, then highest scoring overall up to `k`.
        by_vid: Dict[str, List[Tuple[IndexedSegment, float]]] = {}
        for item in chosen.values():
            by_vid.setdefault(item[0].source.video_id, []).append(item)
        final: Dict[str, Tuple[IndexedSegment, float]] = {}
        for vid in video_ids:
            items = sorted(by_vid.get(vid, []), key=lambda x: -x[1])
            if items:
                final[items[0][0].ref_id] = items[0]
        rest = sorted(
            [x for x in chosen.values() if x[0].ref_id not in final],
            key=lambda x: -x[1],
        )
        for item in rest:
            if len(final) >= k:
                break
            final[item[0].ref_id] = item
        return sorted(final.values(), key=lambda x: -x[1])

    return sorted(chosen.values(), key=lambda x: -x[1])


def extract_window_frames(
    video_path: str | Path,
    out_dir: str | Path,
    start_s: float,
    end_s: float,
    fps: float = 1.5,
    max_frames: int = 16,
) -> List[Tuple[float, float, Path]]:
    """Extract 1-2 fps frames capped at 1024px long side around a ~10s window (8-16 frames max)."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, end_s - start_s)
    # Clamp fps so frames stay within max_frames (e.g. <= 16).
    eff_fps = min(2.0, max(1.0, min(fps, max_frames / dur)))
    pattern = str(dest / "lc_%04d.jpg")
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
                f"fps={eff_fps:.3f},scale='if(gte(iw,ih),min(1024,iw),-2)':'if(gt(ih,iw),min(1024,ih),-2)'",
                "-q:v",
                "3",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []

    files = sorted(dest.glob("lc_*.jpg"))[:max_frames]
    step = 1.0 / eff_fps
    out: List[Tuple[float, float, Path]] = []
    for i, p in enumerate(files):
        s = max(0.0, start_s + i * step)
        e = min(end_s, s + step)
        out.append((s, max(s, e), p))
    return out


def _run_look_closer(
    question: str,
    videos: List[Video],
    text_hits: List[Tuple[IndexedSegment, float]],
    store: JsonStore,
    work_dir: Path,
    clip_text_encoder: Optional[ClipTextEncoderFn],
    window_sampler: WindowFrameSamplerFn,
    frame_qa_fn: FrameQAFn,
) -> List[IndexedSegment]:
    """Inspect 1-2 fps (~10s, 8-16 frames) around mentioned/CLIP/transcript candidate moments."""
    vid_map = {v.id: v for v in videos}
    video_ids = [v.id for v in videos]

    # 1. Gather candidate (video_id, center_time) points.
    # If the user gave explicit timestamps (e.g. "at 2:30"), focus on those first;
    # otherwise use CLIP frame matches and top transcript/caption hits.
    candidates: List[Tuple[str, float]] = []
    explicit_ts = extract_candidate_timestamps(question)
    if explicit_ts:
        for vid in video_ids[:2]:
            dur = vid_map[vid].duration
            for t in explicit_ts[:2]:
                clamped = min(dur, max(0.0, t)) if dur is not None else max(0.0, t)
                candidates.append((vid, clamped))
    else:
        clip_hits = search_clip_frames(
            video_ids, question, store=store, top_k=2, text_encoder=clip_text_encoder
        )
        for cf, _ in clip_hits:
            candidates.append((cf.video_id, 0.5 * (cf.start + cf.end)))

        for seg, _ in text_hits[:2]:
            candidates.append((seg.source.video_id, 0.5 * (seg.source.start + seg.source.end)))

    # Deduplicate candidate windows within 8s in the same video, capping at 2 windows to stay fast.
    unique_cands: List[Tuple[str, float]] = []
    for vid, t in candidates:
        if vid not in vid_map:
            continue
        if not any(cv == vid and abs(ct - t) < 8.0 for cv, ct in unique_cands):
            unique_cands.append((vid, t))
        if len(unique_cands) >= 2:
            break

    if not unique_cands:
        return []

    cache_payload = f"{question}|" + "|".join(f"{v}:{t:.1f}" for v, t in unique_cands)
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
    cached = store.load("chat_look_closer", cache_key, _LookCloserCacheRecord)
    if cached is not None:
        return [
            IndexedSegment(
                ref_id=f"LC{i}",
                text=f"Look-closer visual check: {s.caption}",
                source=Source(video_id=s.video_id, start=s.start, end=s.end, modality="visual"),
            )
            for i, s in enumerate(cached.segments)
        ]

    lc_segments: List[VisualSegment] = []
    for idx, (vid, center) in enumerate(unique_cands):
        v = vid_map[vid]
        win_start = max(0.0, center - 5.0)
        win_end = center + 5.0
        if v.duration is not None:
            win_end = min(v.duration, win_end)
        frame_dir = work_dir / f"lc_{cache_key[:8]}_{idx}"
        try:
            frames = window_sampler(v.path, frame_dir, win_start, win_end, 1.5, 16)
            if not frames:
                continue
            paths = [p for _, _, p in frames[:16]]
            ans = frame_qa_fn(paths, question).strip()
            if ans and "not visible in these frames" not in ans.lower():
                s_ts = frames[0][0]
                e_ts = frames[-1][1]
                lc_segments.append(
                    VisualSegment(video_id=vid, start=s_ts, end=e_ts, caption=ans)
                )
        finally:
            if frame_dir.exists():
                shutil.rmtree(frame_dir, ignore_errors=True)

    store.save(
        "chat_look_closer",
        cache_key,
        _LookCloserCacheRecord(cache_key=cache_key, segments=lc_segments),
    )
    return [
        IndexedSegment(
            ref_id=f"LC{i}",
            text=f"Look-closer visual check: {s.caption}",
            source=Source(video_id=s.video_id, start=s.start, end=s.end, modality="visual"),
        )
        for i, s in enumerate(lc_segments)
    ]


def _run_deep_search(
    question: str,
    videos: List[Video],
    work_dir: Path,
    dense_sampler: DenseSamplerFn,
    frame_qa_fn: FrameQAFn,
    batch_size: int = 12,
) -> List[IndexedSegment]:
    """Sweep whole video(s) at 1 fps in batches with Qwen3-VL and merge positive visual hits."""
    hits: List[IndexedSegment] = []
    for v in videos:
        sweep_dir = work_dir / f"deep_{v.id}"
        try:
            frames = dense_sampler(v.path, sweep_dir, 1.0, v.duration)
            for b_i in range(0, len(frames), batch_size):
                batch = frames[b_i : b_i + batch_size]
                if not batch:
                    continue
                ans = frame_qa_fn([p for _, _, p in batch], question).strip()
                if ans and "not visible in these frames" not in ans.lower():
                    idx_id = f"DS{len(hits)}"
                    hits.append(
                        IndexedSegment(
                            ref_id=idx_id,
                            text=f"Deep-search 1fps visual hit: {ans}",
                            source=Source(
                                video_id=v.id,
                                start=batch[0][0],
                                end=batch[-1][1],
                                modality="visual",
                            ),
                        )
                    )
        finally:
            if sweep_dir.exists():
                shutil.rmtree(sweep_dir, ignore_errors=True)
    return hits


def answer_question(
    req: ChatRequest,
    store: JsonStore,
    work_dir: str | Path,
    llm: Optional[LLMClient] = None,
    embedder: Optional[EmbedderFn] = None,
    clip_text_encoder: Optional[ClipTextEncoderFn] = None,
    window_sampler: WindowFrameSamplerFn = extract_window_frames,
    dense_sampler: DenseSamplerFn = sample_dense_frames,
    frame_qa_fn: Optional[FrameQAFn] = None,
    local_nli: LocalNLIFn = local_nli_score,
) -> ChatResponse:
    """Answer a user question strictly grounded in retrieved video evidence."""
    client = llm or LLMClient()
    standalone_q = rewrite_followup_question(req.question, req.history, client)

    videos = _resolve_scope_videos(req.scope, req.scope_id, store)
    if not videos:
        _write_trace(prompt, " ".join(lines))
        return ChatResponse(
            answer=MISSING_EVIDENCE_REPLY,
            standalone_question=standalone_q,
            found_evidence=False,
        )

    own_embedder = embedder is None
    use_embedder = embedder or SentenceTransformerEmbedder()
    video_ids = [v.id for v in videos]
    work_path = Path(work_dir)

    own_vlm: Optional[Qwen3VLCaptioner] = None
    warning_msg: Optional[str] = None

    try:
        index = _load_scope_index(video_ids, store, embedder=use_embedder)
        route = classify_chat_route(standalone_q)

        # Normalize ref_ids cleanly to E0..Ek / EV0..EVk for strict ID-only LLM citations.
        evidence_segs: List[IndexedSegment] = []
        ref_map: Dict[str, Source] = {}

        if route == "events":
            ev_idx = 0
            for vid in video_ids:
                for ev in store.load_list("events", vid, TimedEvent):
                    if ev.is_replay:
                        continue
                    eid = f"EV{ev_idx}"
                    ev_idx += 1
                    tgt = f" ({ev.target})" if ev.target else ""
                    txt = f"Event: {ev.label} {ev.action}{tgt} [conf={ev.confidence:.2f}]".strip()
                    src = Source(video_id=vid, start=ev.start, end=ev.end, modality="visual")
                    evidence_segs.append(IndexedSegment(ref_id=eid, text=txt, source=src))
                    ref_map[eid] = src

        retrieved = fused_retrieve(
            standalone_q,
            video_ids,
            store=store,
            embedder=use_embedder,
            clip_text_encoder=clip_text_encoder,
            top_k=min(8, max(5, req.top_k)),
        )
        for i, (seg, _) in enumerate(retrieved):
            eid = f"E{i}"
            evidence_segs.append(IndexedSegment(ref_id=eid, text=seg.text, source=seg.source))
            ref_map[eid] = seg.source

        def _get_qa_fn() -> FrameQAFn:
            nonlocal own_vlm
            if frame_qa_fn is not None:
                return frame_qa_fn
            own_vlm = Qwen3VLCaptioner()
            use_zoom = classify_query_weights(standalone_q)["ocr"] > 1.0
            return lambda paths, q: own_vlm.answer_frames(paths, q, include_zoom_crops=use_zoom)

        if req.look_closer:
            lc_segs = _run_look_closer(
                standalone_q,
                videos,
                retrieved,
                store=store,
                work_dir=work_path,
                clip_text_encoder=clip_text_encoder,
                window_sampler=window_sampler,
                frame_qa_fn=_get_qa_fn(),
            )
            for seg in lc_segs:
                evidence_segs.append(seg)
                ref_map[seg.ref_id] = seg.source

        if req.deep_search:
            warning_msg = "Deep search sweeps the full video at 1 fps in batches and is slow."
            ds_segs = _run_deep_search(
                standalone_q,
                videos,
                work_dir=work_path,
                dense_sampler=dense_sampler,
                frame_qa_fn=_get_qa_fn(),
            )
            for seg in ds_segs:
                evidence_segs.append(seg)
                ref_map[seg.ref_id] = seg.source

        def _write_trace(
            llm_prompt_text: str,
            raw_answer_text: str,
        ) -> None:
            import json as _json
            from uuid import uuid4 as _uuid4
            traces_dir = work_path / "traces"
            traces_dir.mkdir(parents=True, exist_ok=True)
            trace_obj = {
                "raw_question": req.question,
                "rewritten_query": standalone_q,
                "intent": "rag_default",
                "tools_called": [
                    {
                        "tool": "fused_retrieve",
                        "args": {
                            "query": standalone_q,
                            "video_ids": video_ids,
                            "top_k": min(8, max(5, req.top_k)),
                        },
                    }
                ],
                "rows_returned": [
                    {
                        "ref_id": seg.ref_id,
                        "video_id": seg.source.video_id,
                        "start": seg.source.start,
                        "end": seg.source.end,
                        "modality": seg.source.modality,
                        "text_preview": seg.text[:200],
                    }
                    for seg in evidence_segs
                ],
                "k_and_thresholds": {
                    "req_top_k": req.top_k,
                    "effective_top_k": min(8, max(5, req.top_k)),
                    "nli_high_confidence": settings.nli_high_confidence,
                },
                "llm_prompt": llm_prompt_text,
                "raw_answer": raw_answer_text,
            }
            trace_file = traces_dir / f"trace_{int(time.time() * 1000)}_{_uuid4().hex[:6]}.json"
            trace_file.write_text(_json.dumps(trace_obj, indent=2), encoding="utf-8")

        if not evidence_segs:
            _write_trace("", MISSING_EVIDENCE_REPLY)
            _write_trace(prompt, " ".join(lines))
        return ChatResponse(
                answer=MISSING_EVIDENCE_REPLY,
                standalone_question=standalone_q,
                used_look_closer=req.look_closer,
                used_deep_search=req.deep_search,
                warning=warning_msg,
                found_evidence=False,
            )

        ev_lines = [
            f"[{seg.ref_id}] {seg.source.tag()} ({seg.source.modality}): {seg.text[:400]}"
            for seg in evidence_segs
        ]
        prompt = (
            f"Question: {standalone_q}\n\n"
            "EVIDENCE WINDOWS:\n" + "\n".join(ev_lines) + "\n\n"
            "Rules:\n"
            "1) Answer using ONLY the evidence windows above. Do NOT use outside knowledge.\n"
            "2) Every claim MUST cite one or more exact ref_ids (e.g. E0, LC0) from the list above.\n"
            "3) If the evidence does not answer the question, set found_answer=false and claims=[].\n"
        )
        draft = client.complete_json(
            prompt,
            _ChatDraftAnswer,
            system_prompt="You are a strict evidence-grounded video Q&A assistant. Never guess.",
            role="chat",
        )

        if not draft.found_answer or not draft.claims:
            _write_trace(prompt, MISSING_EVIDENCE_REPLY)
            _write_trace(prompt, " ".join(lines))
        return ChatResponse(
                answer=MISSING_EVIDENCE_REPLY,
                standalone_question=standalone_q,
                used_look_closer=req.look_closer,
                used_deep_search=req.deep_search,
                warning=warning_msg,
                found_evidence=False,
            )

        claims: List[Claim] = []
        for dc in draft.claims:
            cites: List[Source] = []
            seen = set()
            for r in dc.ref_ids:
                src = ref_map.get(r.strip())
                if src is not None:
                    key = (src.video_id, src.start, src.end, src.modality)
                    if key not in seen:
                        seen.add(key)
                        cites.append(src)
            if cites:
                claims.append(Claim(text=dc.text.strip(), citations=cites))

        if not claims:
            _write_trace(prompt, " ".join(lines))
        return ChatResponse(
                answer=MISSING_EVIDENCE_REPLY,
                standalone_question=standalone_q,
                used_look_closer=req.look_closer,
                used_deep_search=req.deep_search,
                warning=warning_msg,
                found_evidence=False,
            )

        if req.verify:
            claims = [
                _judge_claim(
                    c,
                    index,
                    client,
                    top_k=5,
                    local_nli=local_nli,
                    high_conf_threshold=settings.nli_high_confidence,
                )
                for c in claims
            ]

        all_cites: List[Source] = []
        seen_cites = set()
        lines: List[str] = []
        for c in claims:
            tags = " ".join(s.tag() for s in c.citations)
            sent = c.text if c.text.endswith((".", "!", "?")) else f"{c.text}."
            lines.append(f"{sent} {tags}".strip())
            for s in c.citations:
                k = (s.video_id, s.start, s.end, s.modality)
                if k not in seen_cites:
                    seen_cites.add(k)
                    all_cites.append(s)

        _write_trace(prompt, " ".join(lines))
        return ChatResponse(
            answer=" ".join(lines),
            standalone_question=standalone_q,
            claims=claims,
            citations=all_cites,
            used_look_closer=req.look_closer,
            used_deep_search=req.deep_search,
            warning=warning_msg,
            found_evidence=True,
        )
    finally:
        if own_vlm is not None:
            own_vlm.unload()
        if req.verify:
            unload_nli_models()
        if own_embedder and hasattr(use_embedder, "unload"):
            use_embedder.unload()
