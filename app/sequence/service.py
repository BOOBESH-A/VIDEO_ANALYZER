"""Sequence detection: local rule scoring first, Judge LLM only to break ambiguous ties.

Considers explicit numbering in filenames or on-screen OCR, recap/back-reference
phrases, and topic progression. Returns order=None ('order uncertain') when unclear.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from app.config import settings
from app.llm.client import LLMClient
from app.schemas import AudioSegment, Group, Relationship, Video, VideoContext, VisualSegment
from app.storage import JsonStore

_NUMBER_RE = re.compile(
    r"(?:part|step|episode|ep|lesson|chapter|module|lecture|#)\s*0*([0-9]+)|^0*([0-9]+)[_\-\s]",
    re.IGNORECASE,
)
_RECAP_RE = re.compile(
    r"\b(previously|earlier|last time|in the previous|recap|before this|now that we)\b",
    re.IGNORECASE,
)
_INTRO_RE = re.compile(
    r"\b(welcome to|first|let's start|getting started|introduction|install|setup)\b",
    re.IGNORECASE,
)


class _SequenceOut(BaseModel):
    ordered_video_ids: List[str]
    confidence: float = Field(ge=0.0, le=1.0)
    is_order_clear: bool
    rationale: str = ""


def _video_rule_features(
    vid: str,
    video: Optional[Video],
    ctx: Optional[VideoContext],
    audio: List[AudioSegment],
    visual: List[VisualSegment],
) -> Tuple[Optional[int], int, int]:
    """Return (explicit_number, recap_count, intro_count) extracted locally without LLM."""
    fname = video.filename if video else vid
    num: Optional[int] = None
    if m := _NUMBER_RE.search(fname):
        raw = m.group(1) or m.group(2)
        if raw:
            num = int(raw)

    if num is None:
        for v in visual[:6]:
            if v.ocr_text and (m := _NUMBER_RE.search(v.ocr_text)):
                raw = m.group(1) or m.group(2)
                if raw:
                    num = int(raw)
                    break

    early_audio = " ".join(a.text for a in audio[:3])
    summary = ctx.summary if ctx else ""
    recap_hits = len(_RECAP_RE.findall(early_audio))
    intro_hits = len(_INTRO_RE.findall(f"{fname} {early_audio} {summary}"))
    return num, recap_hits, intro_hits


def _local_rule_order(
    video_ids: List[str],
    videos: Dict[str, Video],
    contexts: Dict[str, VideoContext],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
    relationships: List[Relationship],
) -> Tuple[Optional[List[str]], float]:
    """Attempt deterministic ordering via explicit numbering + recap cues.

    Returns (ordered_ids, confidence) if strictly ordered and clear, else (None, score).
    """
    feats = {
        vid: _video_rule_features(
            vid,
            videos.get(vid),
            contexts.get(vid),
            audio_by_video.get(vid, []),
            visual_by_video.get(vid, []),
        )
        for vid in video_ids
    }

    nums = [feats[v][0] for v in video_ids]
    # Strongest local signal: every video has a distinct explicit part/episode/step number.
    if all(n is not None for n in nums) and len(set(nums)) == len(video_ids):
        ordered = sorted(video_ids, key=lambda v: feats[v][0])  # type: ignore[arg-type, return-value]
        has_recap_confirm = any(feats[v][1] > 0 for v in ordered[1:])
        has_seq_rel = any(r.type == "sequential" for r in relationships)
        conf = 0.90 + (0.04 if has_recap_confirm else 0.0) + (0.03 if has_seq_rel else 0.0)
        return ordered, min(0.98, conf)

    # Clear 2-video recap cue (one has intro/no-recap, the other has explicit back-reference).
    if len(video_ids) == 2 and any(r.type == "sequential" for r in relationships):
        a, b = video_ids
        recap_a, intro_a = feats[a][1], feats[a][2]
        recap_b, intro_b = feats[b][1], feats[b][2]
        if recap_a == 0 and recap_b > 0 and intro_a >= intro_b:
            return [a, b], 0.82
        if recap_b == 0 and recap_a > 0 and intro_b >= intro_a:
            return [b, a], 0.82

    # If relationships are clearly non-sequential (complementary / duplicate / same_topic_independent)
    # and there are no numbering or recap cues, mark uncertain locally without an LLM call.
    non_seq = all(r.type in {"complementary", "duplicate", "same_topic_independent", "unrelated"} for r in relationships)
    no_cues = all(n is None and rc == 0 for n, rc, _ in feats.values())
    if relationships and non_seq and no_cues:
        return None, 0.30

    return None, 0.50


def _extract_cues_text(
    vid: str,
    video: Optional[Video],
    ctx: Optional[VideoContext],
    audio: List[AudioSegment],
    visual: List[VisualSegment],
) -> str:
    fname = video.filename if video else vid
    num, recap_cnt, _ = _video_rule_features(vid, video, ctx, audio, visual)
    early_audio = " ".join(a.text for a in audio[:3])
    late_audio = " ".join(a.text for a in audio[-2:]) if len(audio) > 3 else ""
    ocr_texts = [v.ocr_text for v in visual if v.ocr_text]
    summary = ctx.summary if ctx else ""
    items = ", ".join(f"{it.type}:{it.text}" for it in (ctx.items[:8] if ctx else []))
    return (
        f"Video {vid} (filename='{fname}'):\n"
        f"  number={num}, recap_markers={recap_cnt}\n"
        f"  summary: {summary}\n"
        f"  items: {items}\n"
        f"  early_speech: {early_audio[:220]}\n"
        f"  late_speech: {late_audio[:180]}\n"
        f"  ocr_samples: {' | '.join(ocr_texts[:4])[:220]}"
    )


def order_group_videos(
    group: Group,
    videos: Dict[str, Video],
    contexts: Dict[str, VideoContext],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
    relationships: List[Relationship],
    store: Optional[JsonStore] = None,
    llm: Optional[LLMClient] = None,
    uncertain_threshold: float = settings.sequence_uncertain_threshold,
) -> Group:
    """Order videos using local rules first; call Judge LLM only to break ties on ambiguous pairs."""
    if len(group.video_ids) <= 1:
        updated = group.model_copy(
            update={"order": list(group.video_ids), "order_confidence": 1.0}
        )
        if store is not None:
            store.save("groups", updated.id, updated)
        return updated

    group_set = set(group.video_ids)
    relevant_rels = [
        r for r in relationships if r.video_a in group_set and r.video_b in group_set
    ]

    rule_order, rule_conf = _local_rule_order(
        group.video_ids, videos, contexts, audio_by_video, visual_by_video, relevant_rels
    )
    if rule_order is not None and rule_conf >= uncertain_threshold:
        updated = group.model_copy(
            update={"order": rule_order, "order_confidence": round(rule_conf, 4)}
        )
        if store is not None:
            store.save("groups", updated.id, updated)
        return updated

    # Clearly non-sequential with zero cues: return order uncertain without calling LLM.
    if rule_order is None and rule_conf < 0.40:
        updated = group.model_copy(
            update={"order": None, "order_confidence": round(rule_conf, 4)}
        )
        if store is not None:
            store.save("groups", updated.id, updated)
        return updated

    # Stage 2: Ambiguous tie-break via Judge LLM.
    rel_lines = [
        f"- {r.video_a} <-> {r.video_b}: {r.type} (conf={r.confidence:.2f}) {r.rationale}"
        for r in relevant_rels
    ]
    cue_blocks = [
        _extract_cues_text(
            vid,
            videos.get(vid),
            contexts.get(vid),
            audio_by_video.get(vid, []),
            visual_by_video.get(vid, []),
        )
        for vid in group.video_ids
    ]

    prompt = (
        f"Group {group.id} contains videos: {group.video_ids}.\n"
        "Local rule cues could not determine a unique sequence. Break ties ONLY if there is clear "
        "evidence of numbering, recaps, back-references, or prerequisite progression.\n"
        "If unordered or ambiguous, set is_order_clear=false and low confidence.\n"
        "ordered_video_ids MUST contain each video ID in the group exactly once.\n\n"
        "PAIRWISE RELATIONSHIPS:\n"
        + ("\n".join(rel_lines) if rel_lines else "(none)")
        + "\n\nVIDEO CUES:\n"
        + "\n".join(cue_blocks)
    )

    client = llm or LLMClient()
    out = client.complete_json(
        prompt,
        _SequenceOut,
        system_prompt="You are a conservative sequence tie-breaker. Never guess an order without cues.",
        role="sequence_tiebreak",
    )

    valid_perm = len(out.ordered_video_ids) == len(group.video_ids) and set(
        out.ordered_video_ids
    ) == group_set

    if not valid_perm or not out.is_order_clear or out.confidence < uncertain_threshold:
        updated = group.model_copy(
            update={"order": None, "order_confidence": round(float(out.confidence), 4)}
        )
    else:
        updated = group.model_copy(
            update={
                "order": list(out.ordered_video_ids),
                "order_confidence": round(float(out.confidence), 4),
            }
        )

    if store is not None:
        store.save("groups", updated.id, updated)
    return updated
