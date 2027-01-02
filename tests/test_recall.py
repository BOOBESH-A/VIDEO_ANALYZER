from app.events.recall import (
    build_hurdle_checklist_prompt,
    check_roster_completeness,
    merge_event_passes,
    union_roster_rows,
)


def test_union_roster_rows_and_completeness():
    frame_rows = [
        ("f_start", [{"name": "Alice Smith", "lane": 1}, {"name": "Bob Jones", "lane": 2}]),
        ("f_mid", [{"name": "Alice Smth", "lane": 1}, {"name": "Carol Lee", "lane": 4}]),
    ]
    merged = union_roster_rows(frame_rows)
    assert len(merged) == 3
    alice = [r for r in merged if "Alice" in r["name"]][0]
    assert len(alice["variants"]) == 2
    assert alice["source_frames"] == ["f_start", "f_mid"]

    comp = check_roster_completeness(merged, expected_row_count=4)
    assert comp["count_mismatch"] is True
    assert comp["missing_lanes"] == [3]
    assert comp["needs_high_res_crop"] is True


def test_merge_event_passes_and_prompt():
    prompt = build_hurdle_checklist_prompt(3)
    assert "Hurdle 1:" in prompt
    assert "none_visible" in prompt

    pass_a = [{"event_type": "hurdle_knocked", "start_s": 7.2, "end_s": 7.6}]
    pass_b = [
        {"event_type": "hurdle_knocked", "start_s": 7.4, "end_s": 7.8},
        {"event_type": "hurdle_hit", "start_s": 10.1, "end_s": 10.4},
    ]
    res = merge_event_passes(pass_a, pass_b)
    assert len(res["passes"]) == 3
    assert len(res["events"]) == 2
    assert res["events"][0]["passes_agreed"] == 2
    assert res["events"][0]["confidence"] == 1.0
    assert res["events"][1]["passes_agreed"] == 1
    assert res["events"][1]["confidence"] == 0.5
