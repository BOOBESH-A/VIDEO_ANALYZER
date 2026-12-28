"""Hand-made answer key for evaluating hurdle video counting and lookup accuracy."""
from __future__ import annotations

from typing import Dict, List, Tuple

HURDLE_ANSWER_KEY: Dict[str, object] = {
    "video_name": "hurdles_test.mp4",
    "questions": [
        {
            "question": "How many hurdles did she knock down?",
            "route": "events",
            "expected_count": 2,
            "expected_keywords": ["2", "hurdle"],
        },
        {
            "question": "What lane is she in?",
            "route": "retrieval",
            "expected_keywords": ["lane"],
        },
    ],
}


def evaluate_hurdle_predictions(
    predictions: List[Tuple[str, str, str]],
) -> Dict[str, float]:
    """Score [(question, predicted_route, predicted_answer)] against HURDLE_ANSWER_KEY."""
    gold_qs = HURDLE_ANSWER_KEY["questions"]
    if not gold_qs:
        return {"route_accuracy": 1.0, "answer_keyword_accuracy": 1.0}

    pred_map = {q: (r, a) for q, r, a in predictions}
    route_ok = 0
    ans_ok = 0
    for item in gold_qs:  # type: ignore[attr-defined]
        q = item["question"]
        if q not in pred_map:
            continue
        p_route, p_ans = pred_map[q]
        if p_route == item["route"]:
            route_ok += 1
        low = p_ans.lower()
        if all(kw in low for kw in item["expected_keywords"]):
            ans_ok += 1

    n = len(gold_qs)  # type: ignore[arg-type]
    return {
        "route_accuracy": round(route_ok / n, 4),
        "answer_keyword_accuracy": round(ans_ok / n, 4),
    }
