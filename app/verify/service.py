"""Verification: local NLI model + FAISS retrieval first; Judge LLM only for borderline claims.

Two-stage verification:
1. Retrieve best-matching segments via FAISS for each atomic claim.
2. Score (evidence, claim) locally with a CrossEncoder NLI model.
   - High-confidence entailment/contradiction -> resolved locally (0 LLM calls).
   - Borderline/unsure claims -> routed to the Judge LLM.
Removes unsupported claims, flags them transparently, and triggers one regeneration pass.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from app.config import settings
from app.explain.retriever import IndexedSegment, SegmentIndex
from app.explain.service import generate_group_explanation, render_explanation_text
from app.gpu import release_gpu_memory
from app.llm.client import LLMClient
from app.relations.service import EmbedderFn
from app.schemas import (
    AudioSegment,
    Claim,
    Group,
    GroupExplanation,
    Source,
    Verdict,
    VideoContext,
    VisualSegment,
)
from app.storage import JsonStore

_TAG_STRIP_RE = re.compile(r"\[[A-Za-z0-9_\-]+,\s*[0-9]+(?:\.[0-9]+)?-[0-9]+(?:\.[0-9]+)?\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

LocalNLIFn = Callable[[str, str], Tuple[Verdict, float]]

_NLI_MODEL_CACHE: Dict[str, object] = {}


def unload_nli_models() -> None:
    """Unload any cached local NLI CrossEncoder models from RAM/VRAM."""
    objs = list(_NLI_MODEL_CACHE.values())
    _NLI_MODEL_CACHE.clear()
    release_gpu_memory(*objs)


class _AtomicSplitOut(BaseModel):
    atomic_claims: List[str] = Field(default_factory=list)


class _NLIVerdictOut(BaseModel):
    verdict: Verdict
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_refs: List[str] = Field(default_factory=list)
    rationale: str = ""


def _softmax(logits) -> List[float]:
    import math

    mx = max(logits)
    exps = [math.exp(x - mx) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def local_nli_score(
    premise: str,
    hypothesis: str,
    model_name: str = settings.local_nli_model,
) -> Tuple[Verdict, float]:
    """Score (premise, hypothesis) locally via CrossEncoder NLI, falling back to token overlap."""
    try:
        if model_name not in _NLI_MODEL_CACHE:
            from sentence_transformers import CrossEncoder

            _NLI_MODEL_CACHE[model_name] = CrossEncoder(model_name)
        model = _NLI_MODEL_CACHE[model_name]
        scores = model.predict([(premise, hypothesis)])[0]
        probs = _softmax([float(x) for x in scores])
        # cross-encoder/nli-deberta-v3-small label order: 0=contradiction, 1=entailment, 2=neutral
        id2label = getattr(getattr(model, "model", None), "config", None)
        label_map = getattr(id2label, "id2label", None) or {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }
        named = {str(label_map[i]).lower(): probs[i] for i in range(len(probs))}
        p_entail = named.get("entailment", 0.0)
        p_contra = named.get("contradiction", 0.0)
        p_neutral = named.get("neutral", 0.0)

        if p_entail >= max(p_contra, p_neutral):
            return "supported", round(p_entail, 4)
        if p_contra >= max(p_entail, p_neutral):
            return "unsupported", round(p_contra, 4)
        # Neutral: borderline between partially_supported / unsupported -> trigger judge if low conf
        return "partially_supported", round(max(p_entail, p_neutral) * 0.6, 4)
    except Exception:
        # Lightweight deterministic overlap fallback if local model cannot load offline.
        p_toks = set(_TOKEN_RE.findall(premise.lower()))
        h_toks = set(_TOKEN_RE.findall(hypothesis.lower()))
        if not p_toks or not h_toks:
            return "unsupported", 0.5
        cov = len(p_toks & h_toks) / len(h_toks)
        if cov >= 0.70:
            return "supported", round(min(0.9, cov), 4)
        if cov <= 0.20:
            return "unsupported", round(1.0 - cov, 4)
        return "partially_supported", 0.50


def _decompose_claims(
    explanation: GroupExplanation,
    llm: Optional[LLMClient],
    split_compounds: bool,
) -> List[Claim]:
    """Ensure claims are atomic. Uses existing Claim objects or splits text."""
    base_claims = list(explanation.claims)
    if not base_claims and explanation.text.strip():
        clean_text = _TAG_STRIP_RE.sub("", explanation.text).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
        base_claims = [Claim(text=s, citations=[]) for s in sentences]

    if not split_compounds or llm is None or not base_claims:
        return base_claims

    atomic: List[Claim] = []
    for c in base_claims:
        out = llm.complete_json(
            f"Split the following statement into minimal atomic factual claims (1 fact per item). "
            f"If it is already a single atomic claim, return a 1-element list.\n\nStatement: {c.text}",
            _AtomicSplitOut,
            system_prompt="Decompose statements into atomic, verifiable claims without adding information.",
            role="verify_judge",
        )
        parts = [p.strip() for p in out.atomic_claims if p.strip()] or [c.text]
        for p in parts:
            atomic.append(Claim(text=p, citations=list(c.citations), section=c.section))
    return atomic


def _judge_claim(
    claim: Claim,
    index: SegmentIndex,
    llm: Optional[LLMClient],
    top_k: int,
    local_nli: LocalNLIFn,
    high_conf_threshold: float,
) -> Claim:
    retrieved = index.search(claim.text, top_k=top_k)

    # Also ensure segments overlapping the claim's existing citations are visible.
    by_ref: Dict[str, IndexedSegment] = {seg.ref_id: seg for seg, _ in retrieved}
    ordered_segs: List[IndexedSegment] = [seg for seg, _ in retrieved]
    for seg in index.all_segments():
        for cite in claim.citations:
            if (
                seg.source.video_id == cite.video_id
                and seg.source.modality == cite.modality
                and seg.source.start <= cite.end
                and seg.source.end >= cite.start
            ):
                if seg.ref_id not in by_ref:
                    by_ref[seg.ref_id] = seg
                    ordered_segs.append(seg)

    if not ordered_segs:
        return claim.model_copy(update={"verdict": "unsupported", "confidence": 1.0, "citations": []})

    # Stage 1: Local NLI verification over top matching segments.
    combined_premise = " ".join(seg.text for seg in ordered_segs[:3])
    best_verdict, best_conf = local_nli(combined_premise, claim.text)
    best_seg = ordered_segs[0]

    for seg in ordered_segs[:3]:
        v, conf = local_nli(seg.text, claim.text)
        if v == "supported" and (best_verdict != "supported" or conf > best_conf):
            best_verdict, best_conf, best_seg = v, conf, seg

    if best_verdict == "supported" and best_conf >= high_conf_threshold:
        cites = list(claim.citations) if claim.citations else [best_seg.source]
        return Claim(
            text=claim.text,
            citations=cites[:3],
            section=claim.section,
            verdict="supported",
            confidence=round(float(best_conf), 4),
        )

    if best_verdict == "unsupported" and best_conf >= high_conf_threshold:
        return Claim(
            text=claim.text,
            citations=[],
            section=claim.section,
            verdict="unsupported",
            confidence=round(float(best_conf), 4),
        )

    # Stage 2: Borderline/unsure local NLI -> Judge LLM.
    client = llm or LLMClient()
    ev_lines = [
        f"[{seg.ref_id}] {seg.source.tag()} ({seg.source.modality}): {seg.text}"
        for seg in ordered_segs
    ]
    prompt = (
        f"CLAIM: {claim.text}\n"
        f"(Local NLI borderline check: {best_verdict}, conf={best_conf:.2f})\n\n"
        "EVIDENCE SEGMENTS:\n" + "\n".join(ev_lines) + "\n\n"
        "Using Natural Language Inference (NLI), judge whether the EVIDENCE supports the CLAIM:\n"
        "- supported: every part of the claim is directly entailed by the evidence.\n"
        "- partially_supported: part of the claim is supported, but another detail lacks support or is vague.\n"
        "- unsupported: the evidence contradicts the claim or does not support it.\n"
        "Return supporting_refs (exact ref_ids from above that support the claim, empty if unsupported)."
    )
    judged = client.complete_json(
        prompt,
        _NLIVerdictOut,
        system_prompt="You are a strict NLI fact-checking judge. Never assume facts not in evidence.",
        role="verify_judge",
    )

    supporting_sources: List[Source] = []
    seen = set()
    for r in judged.supporting_refs:
        seg = by_ref.get(r.strip())
        if seg is not None:
            key = (seg.source.video_id, seg.source.start, seg.source.end, seg.source.modality)
            if key not in seen:
                seen.add(key)
                supporting_sources.append(seg.source)

    final_citations = supporting_sources if supporting_sources else list(claim.citations)
    if judged.verdict == "unsupported":
        final_citations = []

    return Claim(
        text=claim.text,
        citations=final_citations[:3],
        section=claim.section,
        verdict=judged.verdict,
        confidence=round(float(judged.confidence), 4),
    )


def verify_group_explanation(
    group: Group,
    explanation: GroupExplanation,
    contexts: Dict[str, VideoContext],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
    store: Optional[JsonStore] = None,
    llm: Optional[LLMClient] = None,
    embedder: Optional[EmbedderFn] = None,
    local_nli: Optional[LocalNLIFn] = None,
    nli_high_confidence: float = settings.nli_high_confidence,
    split_compounds: bool = False,
    top_k: int = 5,
    max_regen: int = 1,
    regenerator: Optional[Callable[[List[str]], GroupExplanation]] = None,
) -> GroupExplanation:
    """Verify every claim via FAISS retrieval + local NLI, routing only unsure cases to Judge LLM."""
    client = llm
    use_nli = local_nli or local_nli_score
    ordered_ids = list(group.order) if group.order else list(group.video_ids)
    index = SegmentIndex.from_group_segments(
        ordered_ids, audio_by_video, visual_by_video, embedder=embedder
    )

    current_exp = explanation
    regenerated = False
    all_flagged: List[Claim] = []

    for attempt in range(max_regen + 1):
        atomic_claims = _decompose_claims(current_exp, client, split_compounds=split_compounds)
        judged_claims = [
            _judge_claim(c, index, client, top_k=top_k, local_nli=use_nli, high_conf_threshold=nli_high_confidence)
            for c in atomic_claims
        ]

        kept: List[Claim] = []
        unsupported: List[Claim] = []
        flagged_this_round: List[Claim] = []
        for jc in judged_claims:
            if jc.verdict == "unsupported":
                unsupported.append(jc)
                flagged_this_round.append(jc)
            elif jc.verdict == "partially_supported":
                kept.append(jc)
                flagged_this_round.append(jc)
            else:
                kept.append(jc)

        if not unsupported or attempt >= max_regen:
            all_flagged.extend(flagged_this_round)
            final_note = current_exp.note
            if unsupported:
                final_note = f"{len(unsupported)} unsupported claim(s) removed after verification."
            verified_exp = GroupExplanation(
                group_id=group.id,
                title=current_exp.title,
                text=(
                    render_explanation_text(kept)
                    if kept
                    else "No claims survived verification against the source videos."
                ),
                claims=kept,
                flagged_claims=all_flagged,
                regenerated=regenerated,
                note=final_note,
            )
            if store is not None:
                store.save("explanations", group.id, verified_exp)
            return verified_exp

        # Regenerate once avoiding unsupported claims.
        all_flagged.extend(unsupported)
        avoid = [u.text for u in all_flagged]
        regenerated = True
        if regenerator is not None:
            current_exp = regenerator(avoid)
        else:
            current_exp = generate_group_explanation(
                group,
                contexts,
                audio_by_video,
                visual_by_video,
                store=None,
                llm=client or LLMClient(),
                embedder=embedder,
                avoid_claims=avoid,
            )

    return current_exp
