from eval.run_eval import run_benchmark


def test_eval_full_beats_baseline_and_ablations():
    # Note: OfflineRuleLLM needs store=None supported in extract_video_context; verify cleanly.
    report = run_benchmark(live=False)
    assert report["full_mvcu"]["relationship_accuracy"] >= report["baseline"]["relationship_accuracy"]
    assert report["full_mvcu"]["grouping_ari"] == 1.0
    assert report["full_mvcu"]["ordering_accuracy"] == 1.0
    assert report["full_mvcu"]["hallucination_rate"] < report["ablation_no_verify"]["hallucination_rate"]
    assert report["full_mvcu"]["hallucination_rate"] < report["baseline"]["hallucination_rate"]

