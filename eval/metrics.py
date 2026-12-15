"""Evaluation metrics for relationship accuracy, grouping, ordering, precision, and hallucination."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from sklearn.metrics import adjusted_rand_score

from app.schemas import Claim, Group, GroupExplanation, Relationship, RelationType

_TOK_RE = re.compile(r"[a-z0-9.:]+")


def _pair_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a < b else (b, a)


def relationship_accuracy(
    predicted: List[Relationship],
    gold: Dict[Tuple[str, str], RelationType],
) -> float:
    """Fraction of gold pairs whose predicted relationship type matches."""
    if not gold:
        return 1.0
    pred_map = {_pair_key(r.video_a, r.video_b): r.type for r in predicted}
    correct = sum(1 for pair, g_type in gold.items() if pred_map.get(_pair_key(*pair)) == g_type)
    return correct / len(gold)


def grouping_quality(
    pred_groups: List[Group],
    gold_groups: List[List[str]],
) -> float:
    """Adjusted Rand Index (ARI) between predicted and gold cluster assignments."""
    gold_label: Dict[str, int] = {}
    for idx, vids in enumerate(gold_groups):
        for v in vids:
            gold_label[v] = idx

    pred_label: Dict[str, int] = {}
    for idx, g in enumerate(pred_groups):
        for v in g.video_ids:
            pred_label[v] = idx

    all_vids = sorted(gold_label.keys())
    if not all_vids:
        return 1.0
    y_true = [gold_label[v] for v in all_vids]
    y_pred = [pred_label.get(v, -1 - i) for i, v in enumerate(all_vids)]
    return float(adjusted_rand_score(y_true, y_pred))


def ordering_accuracy(
    pred_groups: List[Group],
    gold_orders: Dict[str, Optional[List[str]]],
) -> float:
    """Accuracy of group sequence predictions (matches exact order or None when uncertain)."""
    if not pred_groups:
        return 0.0
    matched = 0
    evaluated = 0
    for grp in pred_groups:
        key = ",".join(sorted(grp.video_ids))
        if key not in gold_orders:
            continue
        evaluated += 1
        if grp.order == gold_orders[key]:
            matched += 1
    return matched / evaluated if evaluated > 0 else 0.0


def _token_overlap(a: str, b: str) -> float:
    ta = set(_TOK_RE.findall(a.lower()))
    tb = set(_TOK_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def claim_evidence_precision_and_hallucination(
    explanations: List[GroupExplanation],
    groups_by_id: Dict[str, Group],
    gold_facts_by_video: Dict[str, List[str]],
    match_threshold: float = 0.45,
) -> Tuple[float, float]:
    """Compute (claim_evidence_precision, hallucination_rate) across all claims.

    A claim is counted as evidence-supported if:
    1) it has at least one citation belonging to the group's videos, AND
    2) its text matches at least one gold fact in the cited video(s) above `match_threshold`.
    Claims failing (1) or (2) count toward the hallucination rate.
    """
    claims: List[Tuple[str, Claim]] = []
    for exp in explanations:
        for c in exp.claims:
            claims.append((exp.group_id, c))

    if not claims:
        return 0.0, 0.0

    supported = 0
    for gid, c in claims:
        grp_vids = set(groups_by_id[gid].video_ids) if gid in groups_by_id else set()
        valid_cites = [s for s in c.citations if s.video_id in grp_vids]
        if not valid_cites:
            continue
        candidate_facts: List[str] = []
        for s in valid_cites:
            candidate_facts.extend(gold_facts_by_video.get(s.video_id, []))
        best_match = max((_token_overlap(c.text, f) for f in candidate_facts), default=0.0)
        if best_match >= match_threshold:
            supported += 1

    precision = supported / len(claims)
    hallucination_rate = 1.0 - precision
    return precision, hallucination_rate

