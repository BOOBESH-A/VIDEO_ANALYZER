"""Phase 4: Paraphrase evaluation runner (recall, exact-match, consistency)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.chat.understanding import route_and_answer
from app.store_sqlite import KnowledgeStore


def evaluate_paraphrases(
    eval_path: str | Path,
    store: KnowledgeStore,
    video_id: Optional[str] = None,
) -> Dict[str, Any]:
    data = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    results: Dict[str, Any] = {}

    for key, spec in data.items():
        paraphrases: List[str] = spec["paraphrases"]
        true_ans = spec.get("true_answer")
        qtype = spec.get("type", "lookup")

        answers = [route_and_answer(q, store, video_id=video_id) for q in paraphrases]
        ans_texts = [a["answer"] for a in answers]
        most_common_count = Counter(ans_texts).most_common(1)[0][1] if ans_texts else 0
        consistency = most_common_count / len(ans_texts) if ans_texts else 0.0

        score_info: Dict[str, Any] = {"consistency": round(consistency, 3), "passed": None}
        if true_ans is not None:
            if qtype == "list" and isinstance(true_ans, list):
                found = sum(1 for name in true_ans if name.lower() in ans_texts[0].lower())
                recall = found / len(true_ans) if true_ans else 1.0
                score_info["list_recall"] = round(recall, 3)
                score_info["passed"] = recall == 1.0 and consistency == 1.0
            elif qtype == "count" and isinstance(true_ans, int):
                exact = int(answers[0].get("count") == true_ans)
                score_info["exact_match"] = exact
                score_info["passed"] = bool(exact and consistency == 1.0)

        results[key] = {
            **score_info,
            "sample_answer": ans_texts[0] if ans_texts else "",
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MVCU paraphrase evaluation")
    parser.add_argument("--eval", default="tests/eval_paraphrases.json")
    parser.add_argument("--db", required=True)
    parser.add_argument("--video-id", default=None)
    args = parser.parse_args()

    store = KnowledgeStore(args.db)
    report = evaluate_paraphrases(args.eval, store, video_id=args.video_id)
    print(f"{'Question Group':<26} | {'Consistency':<11} | {'Passed':<8} | Sample Answer")
    print("-" * 90)
    for k, v in report.items():
        print(f"{k:<26} | {v['consistency']:<11} | {str(v['passed']):<8} | {v['sample_answer'][:45]}")


if __name__ == "__main__":
    main()
