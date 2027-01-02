from app.chat.understanding import map_canonical_event, route_and_answer
from app.store_sqlite import KnowledgeStore


def test_list_paraphrases_identical(tmp_path):
    store = KnowledgeStore(tmp_path / "k.db")
    store.add_entity(video_id="v1", name="Alice", lane="1", clip_id="c1")
    store.add_entity(video_id="v1", name="Bob", lane="2", clip_id="c1")

    paraphrases = [
        "list all athletes",
        "list out all the names of the athletes who participated in the race",
        "who ran in this race?",
        "names of the competitors",
        "which athletes are in the race and which lanes are they in",
    ]
    answers = [route_and_answer(q, store, video_id="v1")["answer"] for q in paraphrases]
    assert len(set(answers)) == 1
    assert "Alice" in answers[0] and "Bob" in answers[0]


def test_event_taxonomy_and_count(tmp_path):
    assert map_canonical_event("how many hurdles fell?") == "hurdle_knocked"
    assert map_canonical_event("she crashed into the hurdle") == "hurdle_hit"

    store = KnowledgeStore(tmp_path / "k.db")
    store.add_event(video_id="v1", event_type="hurdle_knocked", start_s=7.2, end_s=7.6, actors=["Alice"], clip_id="c2", confidence=1.0)
    res = route_and_answer("how many hurdles fell?", store, video_id="v1")
    assert res["count"] == 1
    assert "Count: 1" in res["answer"]
