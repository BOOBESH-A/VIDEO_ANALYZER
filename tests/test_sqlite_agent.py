import tempfile
from pathlib import Path
from PIL import Image

from app.chat.agent import VideoAgent, verify_count_two_pass
from app.events.activity import compute_activity_segments
from app.store_sqlite import KnowledgeStore


def test_sqlite_store_and_agent_tools():
    with tempfile.TemporaryDirectory() as d:
        ks = KnowledgeStore(Path(d) / "mvcu.db")
        ks.register_clip("c1", "v1", 1.0, 4.0, "visual")
        ks.register_clip("c2", "v1", 7.0, 9.0, "visual")
        ks.add_entity("v1", "Jane Doe", "c1", lane="Lane 4", country="USA")
        ks.add_event("v1", 7.0, 9.0, "hurdle_knocked", ["Jane Doe"], "c2", confidence=0.92, is_replay=False)
        ks.add_event("v1", 15.0, 17.0, "hurdle_knocked", ["Jane Doe"], "c2", confidence=0.90, is_replay=True)
        ks.add_text_span("v1", 0.0, 10.0, "audio", "Jane Doe clears the first hurdle.", "c1")

        agent = VideoAgent(ks)
        r1 = agent.answer("list all athletes", video_id="v1")
        assert "Jane Doe" in r1["answer"] and r1["clips"] == ["c1"]

        r2 = agent.answer("how many hurdles did she knock?", video_id="v1")
        assert r2["count"] == 1  # replay excluded

        ver = verify_count_two_pass(
            r2["events"],
            "Did she knock the hurdle?",
            pass_a_fn=lambda v, s, e, q: True,
            pass_b_fn=lambda v, s, e, q: False,
        )
        assert ver["status"] == "uncertain"


def test_activity_map_gates_quiet_vs_active():
    with tempfile.TemporaryDirectory() as d:
        f_static = Path(d) / "s.jpg"
        f_active = Path(d) / "a.jpg"
        Image.new("RGB", (32, 32), (20, 20, 20)).save(f_static)
        Image.new("RGB", (32, 32), (220, 220, 220)).save(f_active)

        frames = [(0.0, f_static), (0.5, f_static), (1.0, f_static), (2.0, f_active), (2.5, f_static)]
        segs = compute_activity_segments(frames, activity_threshold=0.05, min_active_s=1.0)
        assert any(active for _, _, active in segs)
        assert any(not active for _, _, active in segs)
