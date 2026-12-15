"""Per-video context: local KeyBERT + spaCy candidate extraction followed by bulk LLM cleanup.

Uses ONLY extracted AudioSegment and VisualSegment records. If no speech was
detected, never calls the LLM on audio and explicitly records 'no speech'.
Long transcripts are chunked into windows bounded by `max_chunk_chars`.
"""
from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from app.config import settings
from app.gpu import release_gpu_memory
from app.llm.client import LLMClient
from app.schemas import (
    AudioSegment,
    ContextItem,
    Source,
    Video,
    VideoContext,
    VideoStatus,
    VisualSegment,
)
from app.storage import JsonStore

_CAP_ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9_.\-]+(?:\s+[A-Z][A-Za-z0-9_.\-]+)*|[A-Z]{2,}[A-Z0-9_]*)\b")

_KEYBERT_MODEL: Optional[object] = None
_SPACY_NLP: Optional[object] = None
_SPACY_TRIED = False
_KEYBERT_TRIED = False


class _DraftContextItem(BaseModel):
    type: Literal["topic", "entity", "event"]
    text: str = Field(min_length=1)
    ref_ids: List[str] = Field(min_length=1)


class _DraftVideoContext(BaseModel):
    summary: str = Field(min_length=1)
    items: List[_DraftContextItem] = Field(default_factory=list)


def extract_local_candidates(
    text: str,
    top_n_topics: int = 8,
    top_n_entities: int = 10,
    use_models: bool = True,
) -> Tuple[List[str], List[str]]:
    """Extract candidate topics (KeyBERT) and entities (spaCy) locally with regex fallback."""
    global _KEYBERT_MODEL, _SPACY_NLP, _SPACY_TRIED, _KEYBERT_TRIED
    cleaned = text.strip()
    if not cleaned:
        return [], []

    topics: List[str] = []
    entities: List[str] = []

    if use_models:
        if not _SPACY_TRIED:
            _SPACY_TRIED = True
            try:
                import spacy

                _SPACY_NLP = spacy.load("en_core_web_sm")
            except Exception:
                _SPACY_NLP = None
        if _SPACY_NLP is not None:
            try:
                doc = _SPACY_NLP(cleaned[:25000])
                seen_e = set()
                for ent in doc.ents:
                    val = ent.text.strip()
                    if len(val) >= 2 and val.lower() not in seen_e:
                        seen_e.add(val.lower())
                        entities.append(val)
                        if len(entities) >= top_n_entities:
                            break
            except Exception:
                pass

        if not _KEYBERT_TRIED:
            _KEYBERT_TRIED = True
            try:
                from keybert import KeyBERT

                _KEYBERT_MODEL = KeyBERT(model=settings.embedding_model)
            except Exception:
                _KEYBERT_MODEL = None
        if _KEYBERT_MODEL is not None:
            try:
                kws = _KEYBERT_MODEL.extract_keywords(
                    cleaned[:12000],
                    keyphrase_ngram_range=(1, 2),
                    stop_words="english",
                    top_n=top_n_topics,
                )
                topics = [kw for kw, _ in kws if kw.strip()]
            except Exception:
                pass

    # Deterministic fallback if spaCy/KeyBERT are unavailable or returned empty.
    if not entities:
        seen = set()
        for m in _CAP_ENTITY_RE.findall(cleaned):
            val = m.strip()
            if len(val) >= 2 and val.lower() not in seen and val not in {"The", "This", "That", "And", "In"}:
                seen.add(val.lower())
                entities.append(val)
                if len(entities) >= top_n_entities:
                    break

    if not topics:
        freq: Dict[str, int] = {}
        for w in re.findall(r"[a-z][a-z0-9_]{3,}", cleaned.lower()):
            if w not in {"this", "that", "with", "from", "have", "will", "your", "they", "what", "when", "then"}:
                freq[w] = freq.get(w, 0) + 1
        topics = [k for k, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:top_n_topics]]

    return topics, entities


def _format_evidence_lines(
    audio_segments: List[AudioSegment],
    visual_segments: List[VisualSegment],
) -> Tuple[List[str], Dict[str, Source], str]:
    lines: List[str] = []
    ref_map: Dict[str, Source] = {}
    plain_parts: List[str] = []

    for i, seg in enumerate(audio_segments):
        ref = f"A{i}"
        ref_map[ref] = Source(
            video_id=seg.video_id,
            start=seg.start,
            end=seg.end,
            modality="audio",
        )
        lines.append(f"[{ref}] (audio {seg.start:.1f}-{seg.end:.1f}s): {seg.text}")
        plain_parts.append(seg.text)

    for j, seg in enumerate(visual_segments):
        ref = f"V{j}"
        ref_map[ref] = Source(
            video_id=seg.video_id,
            start=seg.start,
            end=seg.end,
            modality="visual",
        )
        parts = []
        if seg.caption:
            parts.append(f"caption={seg.caption}")
        if seg.ocr_text:
            parts.append(f"ocr={seg.ocr_text}")
        joined = "; ".join(parts)
        lines.append(f"[{ref}] (visual {seg.start:.1f}-{seg.end:.1f}s): {joined}")
        plain_parts.append(joined)

    return lines, ref_map, "\n".join(plain_parts)


def _chunk_lines(lines: List[str], max_chars: int) -> List[str]:
    """Group formatted evidence lines into chunks bounded by `max_chars`."""
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for ln in lines:
        add_len = len(ln) + 1
        if buf and buf_len + add_len > max_chars:
            chunks.append("\n".join(buf))
            buf = [ln]
            buf_len = len(ln)
        else:
            buf.append(ln)
            buf_len += add_len
    if buf:
        chunks.append("\n".join(buf))
    return chunks


def _ground_items(
    draft_items: List[_DraftContextItem],
    ref_map: Dict[str, Source],
) -> List[ContextItem]:
    grounded: List[ContextItem] = []
    for item in draft_items:
        sources: List[Source] = []
        seen_keys = set()
        for ref in item.ref_ids:
            src = ref_map.get(ref.strip())
            if src is not None:
                key = (src.video_id, src.start, src.end, src.modality)
                if key not in seen_keys:
                    seen_keys.add(key)
                    sources.append(src)
        if sources:
            grounded.append(
                ContextItem(type=item.type, text=item.text.strip(), sources=sources)
            )
    return grounded


def _merge_items(items: List[ContextItem]) -> List[ContextItem]:
    merged: Dict[Tuple[str, str], ContextItem] = {}
    for it in items:
        key = (it.type, it.text.lower().strip())
        if key not in merged:
            merged[key] = ContextItem(type=it.type, text=it.text, sources=list(it.sources))
        else:
            existing = merged[key]
            seen = {(s.video_id, s.start, s.end, s.modality) for s in existing.sources}
            for s in it.sources:
                sk = (s.video_id, s.start, s.end, s.modality)
                if sk not in seen:
                    seen.add(sk)
                    existing.sources.append(s)
    return list(merged.values())


def unload_context_models() -> None:
    """Unload cached KeyBERT and spaCy models to free RAM/VRAM before later stages."""
    global _KEYBERT_MODEL, _SPACY_NLP, _SPACY_TRIED, _KEYBERT_TRIED
    objs = [_KEYBERT_MODEL, _SPACY_NLP]
    _KEYBERT_MODEL = None
    _SPACY_NLP = None
    _SPACY_TRIED = False
    _KEYBERT_TRIED = False
    release_gpu_memory(*objs)


def _reduce_summaries(
    summaries: List[str],
    filename: str,
    client: LLMClient,
    system_prompt: str,
    fan_in: int = 8,
) -> str:
    """Hierarchically merge chunk summaries (map-reduce) without exceeding token limits."""
    cur = [s.strip() for s in summaries if s.strip()]
    if not cur:
        return ""
    if len(cur) == 1:
        return cur[0]

    while len(cur) > 1:
        next_level: List[str] = []
        for i in range(0, len(cur), fan_in):
            batch = cur[i : i + fan_in]
            combined = "\n".join(f"- Part {j}: {s}" for j, s in enumerate(batch, start=1))
            merged = (
                client.complete_text(
                    f"Combine these chronological part summaries for video '{filename}' into one concise, "
                    "factual summary (3-5 sentences) without adding any information not present below:\n\n"
                    f"{combined}",
                    system_prompt=system_prompt,
                    role="context_bulk",
                )
                or " ".join(batch)
            )
            next_level.append(merged.strip())
        cur = next_level
    return cur[0]


def extract_video_context(
    video: Video,
    audio_segments: List[AudioSegment],
    visual_segments: List[VisualSegment],
    store: Optional[JsonStore] = None,
    llm: Optional[LLMClient] = None,
    max_chunk_chars: int = 9000,
    use_local_nlp_models: bool = True,
) -> VideoContext:
    """Pull local KeyBERT/spaCy candidates, then use bulk LLM to clean up, extract events & summarize."""
    no_speech = len(audio_segments) == 0 or video.has_speech is False
    note = "no speech" if no_speech else None

    if not audio_segments and not visual_segments:
        ctx = VideoContext(
            video_id=video.id,
            summary="No speech or visual evidence was extracted from this video.",
            items=[],
            note=note,
        )
        video.status = VideoStatus.CONTEXT_DONE
        if store is not None:
            store.save("context", video.id, ctx)
            store.save_video(video)
        return ctx

    # Do not pass any audio text to the LLM when no speech was detected.
    usable_audio = [] if no_speech else audio_segments
    lines, ref_map, plain_text = _format_evidence_lines(usable_audio, visual_segments)
    cand_topics, cand_entities = extract_local_candidates(
        plain_text, use_models=use_local_nlp_models
    )
    chunks = _chunk_lines(lines, max_chars=max_chunk_chars)

    speech_instruction = (
        "No speech was detected in this video; rely ONLY on the visual segments below."
        if no_speech
        else "Use ONLY the timestamped audio and visual segments below."
    )
    system_prompt = (
        "You are a strict evidence-grounded video analyst. "
        "Never extrapolate beyond the provided transcript and visual segments."
    )

    cand_hint = (
        f"Local candidate topics: {', '.join(cand_topics) or 'none'}\n"
        f"Local candidate entities: {', '.join(cand_entities) or 'none'}\n"
    )

    client = llm or LLMClient()
    all_items: List[ContextItem] = []
    chunk_summaries: List[str] = []

    for idx, chunk_block in enumerate(chunks, start=1):
        part_hdr = f" (Part {idx}/{len(chunks)})" if len(chunks) > 1 else ""
        prompt = (
            f"Video ID: {video.id} (filename: {video.filename}){part_hdr}\n"
            f"{speech_instruction}\n"
            f"{cand_hint}\n"
            "Clean up and ground the candidate topics/entities, extract key events, "
            "and write a concise factual summary.\n"
            "Every item (topic, entity, event) MUST cite one or more exact ref_ids (e.g. 'A0', 'V1') "
            "from the segments below. Do NOT invent facts, names, or timestamps.\n\n"
            f"SEGMENTS:\n{chunk_block}"
        )
        draft = client.complete_json(
            prompt, _DraftVideoContext, system_prompt=system_prompt, role="context_bulk"
        )
        chunk_summaries.append(draft.summary.strip())
        all_items.extend(_ground_items(draft.items, ref_map))

    final_summary = _reduce_summaries(
        chunk_summaries, video.filename, client, system_prompt
    )

    ctx = VideoContext(
        video_id=video.id,
        summary=final_summary.strip(),
        items=_merge_items(all_items),
        note=note,
    )
    video.status = VideoStatus.CONTEXT_DONE
    if store is not None:
        store.save("context", video.id, ctx)
        store.save_video(video)
    return ctx
