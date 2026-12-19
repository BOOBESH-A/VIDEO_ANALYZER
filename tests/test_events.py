import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

from app.events.extractor import extract_timed_events, merge_overlapping_events
from app.events.shots import detect_shots_and_replays
from app.events.tracker import track_people_in_shots
from app.schemas import ShotSegment, TimedEvent
from app.storage import JsonStore


def test_shot_split_flags_replays():
    with tempfile.TemporaryDirectory() as d:
        f_race = Path(d) / "race.jpg"
        f_other = Path(d) / "other.jpg"
        Image.new("RGB", (64, 64), (180, 60, 60)).save(f_race)
        img2 = Image.new("RGB", (64, 64), (20, 20, 20))
        for x in range(32):
            for y in range(64):
                img2.putpixel((x, y), (240, 240, 240))
        img2.save(f_other)

        # Cut at 10s and 20s; shot 2 matches shot 0 -> flagged as replay
        def fake_mid(vp, od, s, e):
            return f_other if 10.0 <= s < 20.0 else f_race

        shots = detect_shots_and_replays(
            "v_hurdle",
            "hurdle.mp4",
            duration=30.0,
            work_dir=d,
            cut_detector=lambda vp, th: [10.0, 20.0],
            mid_sampler=fake_mid,
        )
        assert len(shots) == 3
        assert shots[0].is_replay is False
        assert shots[1].is_replay is False
        assert shots[2].is_replay is True and shots[2].replay_of == "shot_000"


def test_tracker_links_person_across_frames_and_skips_replays():
    shots = [
        ShotSegment(video_id="v1", start=0.0, end=2.0, shot_id="shot_000", is_replay=False),
        ShotSegment(video_id="v1", start=2.0, end=4.0, shot_id="shot_001", is_replay=True),
    ]
    frames = {
        "shot_000": [(0.0, Path("f0.jpg")), (0.5, Path("f1.jpg"))],
        "shot_001": [(2.0, Path("f2.jpg"))],
    }

    def fake_det(p: Path):
        if p.name == "f0.jpg":
            return [((10.0, 10.0, 50.0, 90.0), 0.9)]
        if p.name == "f1.jpg":
            return [((14.0, 12.0, 54.0, 92.0), 0.95)]
        raise AssertionError("Replay shot should not be tracked")

    tracks = track_people_in_shots("v1", shots, frames, detector=fake_det)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].start == 0.0 and tracks[0].end == 0.5


def test_8fps_event_extraction_skips_replays_and_merges_overlaps():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        shots = [
            ShotSegment(video_id="v1", start=0.0, end=4.0, shot_id="shot_000", is_replay=False),
            ShotSegment(video_id="v1", start=4.0, end=8.0, shot_id="shot_001", is_replay=True),
        ]

        def fake_sampler(vp, od, s, e, fps):
            p = Path(od) / "ev.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
            return [p]

        # Overlapping clips (0-2.5s, 1.5-4.0s) both report hurdle 2 contact -> merged into 1 event
        def fake_qa(frames, prompt):
            return '{"events": [{"label": "hurdle", "action": "contact", "target": "hurdle 2", "confidence": 0.9}]}'

        events = extract_timed_events(
            "v1",
            "hurdle.mp4",
            shots,
            work_dir=d,
            store=store,
            clip_sampler=fake_sampler,
            clip_qa=fake_qa,
        )
        assert len(events) == 1
        assert events[0].label == "hurdle" and events[0].target == "hurdle 2"
        assert events[0].start == 0.0 and events[0].end == 4.0
        assert store.load_list("events", "v1", TimedEvent) == events


def test_chat_routes_counting_question_to_event_index():
    from types import SimpleNamespace
    from app.chat.service import answer_question, classify_chat_route
    from app.llm.client import LLMClient
    from app.schemas import ChatRequest, Video

    assert classify_chat_route("How many hurdles did she hit?") == "events"
    assert classify_chat_route("What is the presenter's name?") == "retrieval"

    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        store.save_video(Video(id="v1", filename="hurdle.mp4", path="hurdle.mp4", duration=20.0))
        store.save(
            "events",
            "v1",
            [
                TimedEvent(video_id="v1", start=3.1, end=3.5, event_id="ev_001", label="hurdle", action="contact", target="hurdle 2", is_replay=False),
                TimedEvent(video_id="v1", start=7.2, end=7.6, event_id="ev_002", label="hurdle", action="contact", target="hurdle 4", is_replay=False),
                TimedEvent(video_id="v1", start=15.0, end=15.5, event_id="ev_003", label="hurdle", action="contact", target="hurdle 4", is_replay=True),
            ],
        )
        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"found_answer": true, "claims": [{"text": "She hit 2 hurdles (hurdle 2 and hurdle 4)", "ref_ids": ["EV0", "EV1"]}]}'
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
        )
        resp = answer_question(
            ChatRequest(question="How many hurdles did she hit?", scope="video", scope_id="v1"),
            store=store,
            work_dir=d,
            llm=llm,
            embedder=lambda texts: np.ones((len(texts), 4), dtype=np.float32),
        )
        assert resp.found_evidence is True
        assert "[v1, 3.1-3.5]" in resp.answer and "[v1, 7.2-7.6]" in resp.answer
        assert "15.0" not in resp.answer  # replay excluded
