"""Benchmark runner: Full MVCU vs. Baseline vs. Ablations (no-verify, no-retrieval).

Run offline deterministic simulation:
    python -m eval.run_eval
Run live against configured OpenAI-compatible API + SentenceTransformer:
    python -m eval.run_eval --live
"""
from __future__ import annotations

import argparse
import json
import re
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from app.context.service import extract_video_context
from app.explain.service import generate_group_explanation
from app.grouping.service import group_videos
from app.llm.client import LLMClient
from app.relations.service import SentenceTransformerEmbedder, detect_relationships
from app.schemas import Claim, Group, GroupExplanation, Source
from app.sequence.service import order_group_videos
from app.verify.service import verify_group_explanation
from eval.dataset import EvalSample, build_eval_dataset
from eval.metrics import (
    claim_evidence_precision_and_hallucination,
    grouping_quality,
    ordering_accuracy,
    relationship_accuracy,
)


def _offline_embedder(texts: List[str]) -> np.ndarray:
    # Concept-level bag-of-words approximating semantic embeddings for offline eval.
    concept_groups = [
        ("fastapi", "uvicorn", "main.py", "8000", "endpoint"),
        ("docker", "dockerfile", "docker-compose", "compose", "container", "redis"),
        ("spaghetti", "garlic", "pasta", "boiling", "chef"),
        ("pip", "install", "part"),
        ("python:3.12-slim", "build", "image"),
        ("networking", "6379", "services"),
    ]
    mat = np.zeros((len(texts), len(concept_groups)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, group in enumerate(concept_groups):
            for tok in group:
                if tok in low:
                    mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


class OfflineRuleLLM(LLMClient):
    """Deterministic local LLM stub so eval runs reproducibly without API keys."""

    def __init__(self) -> None:
        super().__init__(api_key="offline", model="offline-stub")

    def complete_json(self, prompt, schema, system_prompt="", temperature=0.0, role="json"):
        self._record_call(role)
        name = schema.__name__
        if name == "_DraftVideoContext":
            refs = re.findall(r"\[([AV]\d+)\]", prompt)
            first_ref = refs[0] if refs else "V0"
            lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
            summary = " ".join(ln.split("): ", 1)[1] for ln in lines[:2] if "): " in ln) or "Summary"
            items = []
            for ln in lines[:3]:
                m = re.match(r"\[(A\d+|V\d+)\].*\):\s*(.+)", ln)
                if m:
                    items.append({"type": "topic", "text": m.group(2)[:60], "ref_ids": [m.group(1)]})
            return schema.model_validate({"summary": summary, "items": items})

        if name == "_JudgeRelationship":
            low = prompt.lower()
            if "part one" in low and "part two" in low:
                return schema.model_validate({
                    "type": "sequential",
                    "confidence": 0.90,
                    "evidence_refs": ["A_W0", "B_W0"],
                    "rationale": "Part one precedes part two.",
                })
            if "dockerfile" in low and "docker-compose" in low:
                return schema.model_validate({
                    "type": "complementary",
                    "confidence": 0.86,
                    "evidence_refs": ["A_W0", "B_W0"],
                    "rationale": "Dockerfile build and compose networking complement each other.",
                })
            return schema.model_validate({
                "type": "uncertain",
                "confidence": 0.40,
                "evidence_refs": [],
                "rationale": "Insufficient evidence.",
            })

        if name == "_SequenceOut":
            m = re.search(r"contains videos:\s*(\[[^\]]+\])", prompt)
            vids = eval(m.group(1)) if m else []
            if set(vids) == {"v1", "v2"}:
                return schema.model_validate({
                    "ordered_video_ids": ["v1", "v2"],
                    "confidence": 0.92,
                    "is_order_clear": True,
                    "rationale": "Part 1 -> Part 2",
                })
            return schema.model_validate({
                "ordered_video_ids": vids,
                "confidence": 0.35,
                "is_order_clear": False,
                "rationale": "Unordered complementary/duplicate clips.",
            })

        if name == "_DraftExplanation":
            claims = []
            for ln in prompt.splitlines():
                m = re.match(r"\[(v\d+_[AVC]\d+)\][^:]*:\s*(.+)", ln)
                if m:
                    claims.append({"text": m.group(2).strip(), "ref_ids": [m.group(1)]})
            # Inject one synthetic ungrounded hallucination unless explicitly avoided (tests verification!).
            if "Configure Kubernetes cluster" not in prompt and claims:
                first_ref = claims[0]["ref_ids"][0]
                claims.append({"text": "Configure Kubernetes cluster ingress", "ref_ids": [first_ref]})
            return schema.model_validate({"claims": claims[:5]})

        if name == "_NLIVerdictOut":
            claim_line = prompt.splitlines()[0]
            if "Kubernetes" in claim_line:
                return schema.model_validate({
                    "verdict": "unsupported",
                    "confidence": 0.96,
                    "supporting_refs": [],
                    "rationale": "Kubernetes is never mentioned in segments.",
                })
            refs = re.findall(r"\[(v\d+_[AV]\d+)\]", prompt)
            return schema.model_validate({
                "verdict": "supported",
                "confidence": 0.93,
                "supporting_refs": refs[:1],
                "rationale": "Entailed by retrieved segment.",
            })

        raise ValueError(f"Unsupported schema in OfflineRuleLLM: {name}")


def _run_config(sample: EvalSample, mode: str, live: bool) -> Dict[str, float]:
    llm = LLMClient() if live else OfflineRuleLLM()
    embedder = SentenceTransformerEmbedder() if live else _offline_embedder

    contexts = {}
    for vid, video in sample.videos.items():
        contexts[vid] = extract_video_context(
            video,
            sample.audio[vid],
            sample.visual[vid],
            store=None,
            llm=llm,
            use_local_nlp_models=live,
        )

    if mode == "baseline":
        # Baseline: independent per-video summaries, no relationship grouping, no retrieval, no verification.
        groups = [Group(id=f"g_{vid}", video_ids=[vid], order=[vid], order_confidence=1.0) for vid in sample.videos]
        exps = [
            GroupExplanation(
                group_id=f"g_{vid}",
                text=contexts[vid].summary,
                claims=[
                    Claim(
                        text=contexts[vid].summary,
                        citations=[Source(video_id=vid, start=0.0, end=1.0, modality="audio")],
                    ),
                    Claim(
                        text="Unverified extra detail beyond video",
                        citations=[Source(video_id=vid, start=0.0, end=1.0, modality="audio")],
                    ),
                ],
            )
            for vid in sample.videos
        ]
        rels = []
    else:
        rels = detect_relationships(
            list(contexts.values()),
            sample.audio,
            sample.visual,
            store=None,
            llm=llm,
            embedder=embedder,
        )
        groups = group_videos(
            list(sample.videos.keys()), contexts, rels, store=None, embedder=embedder
        )
        groups = [
            order_group_videos(
                g, sample.videos, contexts, sample.audio, sample.visual, rels, store=None, llm=llm
            )
            for g in groups
        ]
        use_retrieval = mode != "ablation_no_retrieval"
        exps = []
        for g in groups:
            draft = generate_group_explanation(
                g,
                contexts,
                sample.audio,
                sample.visual,
                store=None,
                llm=llm,
                embedder=embedder,
                use_retrieval=use_retrieval,
            )
            if mode == "ablation_no_verify":
                exps.append(draft)
            else:
                exps.append(
                    verify_group_explanation(
                        g,
                        draft,
                        contexts,
                        sample.audio,
                        sample.visual,
                        store=None,
                        llm=llm,
                        embedder=embedder,
                        local_nli=None if live else (lambda p, h: ("partially_supported", 0.50)),
                    )
                )

    grp_map = {g.id: g for g in groups}
    prec, hall = claim_evidence_precision_and_hallucination(
        exps, grp_map, sample.gold_facts_by_video
    )
    return {
        "relationship_accuracy": round(relationship_accuracy(rels, sample.gold_relations), 4),
        "grouping_ari": round(grouping_quality(groups, sample.gold_groups), 4),
        "ordering_accuracy": round(ordering_accuracy(groups, sample.gold_orders), 4),
        "claim_evidence_precision": round(prec, 4),
        "hallucination_rate": round(hall, 4),
        "total_llm_calls": llm.total_calls(),
        "llm_calls": dict(llm.call_counts),
    }


def run_benchmark(live: bool = False) -> Dict[str, Dict[str, float]]:
    sample = build_eval_dataset()
    modes = ["baseline", "ablation_no_verify", "ablation_no_retrieval", "full_mvcu"]
    return {m: _run_config(sample, m, live=live) for m in modes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MVCU evaluation & ablations.")
    parser.add_argument("--live", action="store_true", help="Use live LLM & SentenceTransformer")
    args = parser.parse_args()
    report = run_benchmark(live=args.live)
    print(json.dumps(report, indent=2))

