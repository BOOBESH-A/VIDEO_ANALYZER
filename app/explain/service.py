"""Unified explanation: cross-video FAISS retrieval + strictly cited synthesis."""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from app.explain.retriever import IndexedSegment, SegmentIndex
from app.llm.client import LLMClient
from app.relations.service import EmbedderFn
from app.schemas import (
    AudioSegment,
    Claim,
    Group,
    GroupExplanation,
    Source,
    VideoContext,
    VisualSegment,
)
from app.storage import JsonStore


class _DraftClaim(BaseModel):
    section: str = ""
    text: str = Field(min_length=1)
    ref_ids: List[str] = Field(min_length=1)


class _DraftExplanation(BaseModel):
    title: str = ""
    claims: List[_DraftClaim] = Field(default_factory=list)


def render_explanation_text(claims: List[Claim]) -> str:
    """Render claims into organized markdown sections with [video_id, start-end] tags."""
    if not claims:
        return ""

    has_sections = any(c.section.strip() for c in claims)
    if not has_sections:
        lines: List[str] = []
        for c in claims:
            tags = " ".join(src.tag() for src in c.citations)
            sentence = c.text.strip()
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            lines.append(f"{sentence} {tags}".strip())
        return " ".join(lines)

    grouped: "OrderedDict[str, List[Claim]]" = OrderedDict()
    for c in claims:
        sec = c.section.strip() or "Overview"
        grouped.setdefault(sec, []).append(c)

    blocks: List[str] = []
    for sec, sec_claims in grouped.items():
        sec_lines = [f"### {sec}"]
        for c in sec_claims:
            tags = " ".join(src.tag() for src in c.citations)
            sentence = c.text.strip()
            if not sentence.endswith((".", "!", "?")):
                sentence += "."
            sec_lines.append(f"- {sentence} {tags}".strip())
        blocks.append("\n".join(sec_lines))
    return "\n\n".join(blocks)


def _evenly_sample(seq: list, k: int) -> list:
    if len(seq) <= k or k <= 0:
        return list(seq)
    if k == 1:
        return [seq[0]]
    step = (len(seq) - 1) / (k - 1)
    seen = set()
    out = []
    for i in range(k):
        idx = round(i * step)
        if idx not in seen:
            seen.add(idx)
            out.append(seq[idx])
    return out


def _gather_retrieval_evidence(
    ordered_ids: List[str],
    contexts: Dict[str, VideoContext],
    index: SegmentIndex,
    top_k: int,
    max_chars: int = 10000,
) -> List[IndexedSegment]:
    """Retrieve diverse cross-video evidence covering every topic and full timeline."""
    chosen: Dict[str, IndexedSegment] = {}
    all_segs = index.all_segments()

    # 1. Sample ContextItems evenly from start to end so late topics are queried equally.
    for vid in ordered_ids:
        ctx = contexts.get(vid)
        if not ctx:
            continue
        for item in _evenly_sample(ctx.items, 14):
            for seg, _ in index.search(item.text, top_k=1, video_ids={vid}):
                chosen.setdefault(seg.ref_id, seg)

    # 2. Temporal bucket coverage across 0%..100% of each video's segments.
    for vid in ordered_ids:
        vid_segs = [s for s in all_segs if s.source.video_id == vid]
        if not vid_segs:
            continue
        buckets = min(8, len(vid_segs))
        for b in range(buckets):
            start_i = (b * len(vid_segs)) // buckets
            end_i = ((b + 1) * len(vid_segs)) // buckets
            slice_segs = vid_segs[start_i:end_i]
            if slice_segs and not any(s.ref_id in chosen for s in slice_segs):
                mid = slice_segs[len(slice_segs) // 2]
                chosen[mid.ref_id] = mid

    # 3. Cross-video combined query when multiple videos exist.
    if len(ordered_ids) > 1:
        combined_query = " ".join(
            f"{contexts[v].summary} " + " ".join(it.text for it in _evenly_sample(contexts[v].items, 4))
            for v in ordered_ids
            if v in contexts
        ).strip()
        if combined_query:
            for seg, _ in index.search(combined_query, top_k=min(8, top_k)):
                chosen.setdefault(seg.ref_id, seg)

    if not chosen:
        for seg in _evenly_sample(all_segs, top_k):
            chosen[seg.ref_id] = seg

    # Sort chronologically, then evenly sample across the full timeline to fit budget
    # (never truncate from the end, which would drop the second half of long videos).
    vid_rank = {vid: i for i, vid in enumerate(ordered_ids)}
    ordered_segs = sorted(
        chosen.values(),
        key=lambda s: (vid_rank.get(s.source.video_id, 999), s.source.start, s.source.end),
    )

    budget_limit = max(top_k, len(ordered_ids) * 18)
    if len(ordered_segs) > budget_limit:
        ordered_segs = _evenly_sample(ordered_segs, budget_limit)

    while len(ordered_segs) > 1 and sum(min(len(s.text), 350) + 45 for s in ordered_segs) > max_chars:
        ordered_segs = _evenly_sample(ordered_segs, len(ordered_segs) - 2)

    return ordered_segs


def generate_group_explanation(
    group: Group,
    contexts: Dict[str, VideoContext],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
    store: Optional[JsonStore] = None,
    llm: Optional[LLMClient] = None,
    embedder: Optional[EmbedderFn] = None,
    use_retrieval: bool = True,
    top_k: int = 24,
    avoid_claims: Optional[List[str]] = None,
) -> GroupExplanation:
    """Generate ONE unified, strictly cited, section-organized explanation for a Group."""
    ordered_ids = list(group.order) if group.order else list(group.video_ids)
    index = SegmentIndex.from_group_segments(
        ordered_ids, audio_by_video, visual_by_video, embedder=embedder
    )

    ref_map: Dict[str, Source] = {}
    evidence_lines: List[str] = []

    if use_retrieval and index.all_segments():
        selected = _gather_retrieval_evidence(ordered_ids, contexts, index, top_k=top_k)
        for seg in selected:
            ref_map[seg.ref_id] = seg.source
            snippet = seg.text if len(seg.text) <= 350 else seg.text[:347].rstrip() + "..."
            evidence_lines.append(
                f"[{seg.ref_id}] {seg.source.tag()} ({seg.source.modality}): {snippet}"
            )
    else:
        # Ablation / fallback mode without FAISS segment retrieval: use per-video context items.
        for vid in ordered_ids:
            ctx = contexts.get(vid)
            if not ctx:
                continue
            for idx, it in enumerate(ctx.items[:12]):
                ref = f"{vid}_C{idx}"
                ref_map[ref] = it.sources[0]
                evidence_lines.append(f"[{ref}] {it.sources[0].tag()} ({it.type}): {it.text}")

    if not evidence_lines:
        exp = GroupExplanation(
            group_id=group.id,
            title=f"Summary ({', '.join(ordered_ids)})",
            text="Insufficient grounded audio or visual evidence to explain this group.",
            claims=[],
            note="no grounded evidence",
        )
        if store is not None:
            store.save("explanations", group.id, exp)
        return exp

    order_note = (
        f"Confirmed video sequence: {' -> '.join(ordered_ids)}."
        if group.order
        else f"Video order is UNCERTAIN among {ordered_ids}; do NOT assume or state a temporal order."
    )
    if len(ordered_ids) == 1:
        order_note = f"Single video ({ordered_ids[0]}): organize chronologically from beginning to end."

    context_overview = "\n".join(
        f"- {vid}: {contexts[vid].summary}" for vid in ordered_ids if vid in contexts and contexts[vid].summary
    )
    avoid_note = ""
    if avoid_claims:
        avoid_note = (
            "\nPreviously rejected unsupported claims (DO NOT repeat or paraphrase these):\n- "
            + "\n- ".join(avoid_claims)
            + "\n"
        )

    prompt = (
        f"Group {group.id} videos: {ordered_ids}\n"
        f"{order_note}\n"
        f"{avoid_note}\n"
        f"HIGH-LEVEL TOPIC COVERAGE:\n{context_overview or '(see evidence below)'}\n\n"
        "Write ONE well-structured, comprehensive, user-friendly explanation covering ALL major topics "
        "across the entire duration of the video(s) (beginning, middle, and end).\n"
        "Output JSON with:\n"
        "- title: a clear, descriptive content title (e.g., 'SQL DML Commands: INSERT, UPDATE, and DELETE'), "
        "with NO video IDs or timestamps in the title.\n"
        "- claims: a list of 6-14 clear, non-redundant atomic factual claims organized under short topic "
        "`section` headings (e.g., 'Overview', 'INSERT Command', 'UPDATE Command', 'DELETE & TRUNCATE').\n"
        "Rules:\n"
        "1) Use ONLY the evidence lines below. Do NOT use outside knowledge.\n"
        "2) Every claim MUST cite 1 to 3 exact ref_ids (e.g., v1_A0, v1_V2) that directly support it.\n"
        "3) Cover every major topic present in the evidence (do not stop after the first topic).\n"
        "4) Write clear, direct sentences for end users (avoid meta-phrases like 'The presenter says...').\n\n"
        "EVIDENCE:\n" + "\n".join(evidence_lines)
    )

    client = llm or LLMClient()
    draft = client.complete_json(
        prompt,
        _DraftExplanation,
        system_prompt="You are a strict evidence-grounded technical writer. Every claim must map to cited evidence.",
        role="explain_write",
    )

    claims: List[Claim] = []
    for dc in draft.claims:
        cites: List[Source] = []
        seen = set()
        for ref in dc.ref_ids:
            src = ref_map.get(ref.strip())
            if src is not None:
                key = (src.video_id, src.start, src.end, src.modality)
                if key not in seen:
                    seen.add(key)
                    cites.append(src)
        if cites:
            claims.append(
                Claim(
                    text=dc.text.strip(),
                    citations=cites[:3],
                    section=dc.section.strip(),
                )
            )

    title = draft.title.strip() or f"Overview: {', '.join(ordered_ids)}"
    exp = GroupExplanation(
        group_id=group.id,
        title=title,
        text=render_explanation_text(claims),
        claims=claims,
    )
    if store is not None:
        store.save("explanations", group.id, exp)
    return exp
