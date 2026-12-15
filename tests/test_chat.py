import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from app.chat.service import (
    MISSING_EVIDENCE_REPLY,
    answer_question,
    extract_candidate_timestamps,
)
from app.llm.client import LLMClient
from app.schemas import AudioSegment, ChatRequest, ChatTurn, Group, Video, VisualSegment
from app.storage import JsonStore


def tiny_embedder(texts):
    vocab = ["fastapi", "uvicorn", "docker", "postgres", "redis", "port"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def _seed_two_videos(store: JsonStore):
    v1 = Video(id="v1", filename="part1.mp4", path="v1.mp4", duration=120.0, has_speech=True)
    v2 = Video(id="v2", filename="part2.mp4", path="v2.mp4", duration=120.0, has_speech=True)
    store.save_video(v1)
    store.save_video(v2)
    store.save(
        "audio",
        "v1",
        [
            AudioSegment(video_id="v1", start=0.0, end=30.0, text="Install FastAPI with pip."),
            AudioSegment(video_id="v1", start=30.0, end=60.0, text="Configure FastAPI routes."),
            AudioSegment(video_id="v1", start=60.0, end=90.0, text="FastAPI runs on ASGI."),
        ],
    )
    store.save(
        "audio",
        "v2",
        [
            AudioSegment(video_id="v2", start=0.0, end=30.0, text="Start uvicorn on port 8000."),
        ],
    )
    store.save("visual", "v1", [])
    store.save("visual", "v2", [VisualSegment(video_id="v2", start=10.0, end=20.0, caption="Terminal")])
    store.save("groups", "g01", Group(id="g01", video_ids=["v1", "v2"], order=["v1", "v2"]))


def test_chat_per_video_quota_followup_rewrite_and_id_rejection():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        _seed_two_videos(store)

        captured_prompts = []
        responses = iter([
            "What port does uvicorn run on?",  # follow-up rewrite
            '{"found_answer": true, "claims": ['
            '{"text": "Uvicorn runs on port 8000", "ref_ids": ["E1"]},'
            '{"text": "Fake claim", "ref_ids": ["INVALID_ID"]}'
            "]}",
        ])

        def fake_create(**kw):
            captured_prompts.append(kw["messages"][-1]["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))]
            )

        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))),
        )
        req = ChatRequest(
            question="What port does it use?",
            scope="group",
            scope_id="g01",
            history=[
                ChatTurn(role="user", content="How is uvicorn started?"),
                ChatTurn(role="assistant", content="Start uvicorn from the terminal."),
            ],
            verify=True,
            top_k=5,
        )
        resp = answer_question(
            req,
            store=store,
            work_dir=f"{d}/chat",
            llm=llm,
            embedder=tiny_embedder,
            local_nli=lambda p, h: ("supported", 0.92),
        )
        assert resp.standalone_question == "What port does uvicorn run on?"
        assert resp.found_evidence is True
        # Per-video quota ensures both v1 and v2 appear in evidence windows
        assert "[v1," in captured_prompts[1] and "[v2," in captured_prompts[1]
        # Invalid ref_id rejected; valid claim verified
        assert len(resp.claims) == 1
        assert resp.claims[0].verdict == "supported"
        assert resp.citations[0].video_id in {"v1", "v2"}


def test_chat_missing_evidence_returns_fixed_fallback():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        _seed_two_videos(store)
        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content='{"found_answer": false, "claims": []}'
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
        )
        resp = answer_question(
            ChatRequest(question="What is the Kubernetes pod limit?", scope="all"),
            store=store,
            work_dir=f"{d}/chat",
            llm=llm,
            embedder=tiny_embedder,
        )
        assert resp.found_evidence is False
        assert resp.answer == MISSING_EVIDENCE_REPLY


def test_chat_look_closer_caches_and_deep_search_warns():
    assert extract_candidate_timestamps("Check at 2:30 and at 10s") == [150.0, 10.0]

    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        _seed_two_videos(store)

        qa_calls = []

        def fake_window_sampler(vp, od, s, e, fps, max_f):
            p = Path(od) / "f.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
            return [(85.0, 87.0, p)]

        def fake_dense_sampler(vp, od, fps, dur):
            p = Path(od) / "d.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
            return [(0.0, 1.0, p)]

        def fake_qa(paths, q):
            qa_calls.append(len(paths))
            return "The button says Deploy Now."

        llm_calls = iter([
            '{"found_answer": true, "claims": [{"text": "The screen shows a Deploy Now button", "ref_ids": ["LC0"]}]}',
            '{"found_answer": true, "claims": [{"text": "The screen shows a Deploy Now button", "ref_ids": ["LC0"]}]}',
            '{"found_answer": true, "claims": [{"text": "Deploy Now appears in deep search", "ref_ids": ["DS0"]}]}',
        ])
        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=next(llm_calls)))]
                        )
                    )
                )
            ),
        )

        # Look closer round 1 (runs frame QA) + round 2 (hits cache!)
        r1 = answer_question(
            ChatRequest(question="What does the button say at 1:30?", scope="video", scope_id="v1", look_closer=True),
            store=store,
            work_dir=f"{d}/chat",
            llm=llm,
            embedder=tiny_embedder,
            window_sampler=fake_window_sampler,
            frame_qa_fn=fake_qa,
        )
        r2 = answer_question(
            ChatRequest(question="What does the button say at 1:30?", scope="video", scope_id="v1", look_closer=True),
            store=store,
            work_dir=f"{d}/chat",
            llm=llm,
            embedder=tiny_embedder,
            window_sampler=fake_window_sampler,
            frame_qa_fn=fake_qa,
        )
        assert r1.used_look_closer is True and "[v1, 85.0-87.0]" in r1.answer
        assert r2.answer == r1.answer
        assert len(qa_calls) == 1  # cached on second call!

        # Deep search sweeps at 1 fps and warns that it is slow
        r3 = answer_question(
            ChatRequest(question="Find Deploy Now button", scope="video", scope_id="v1", deep_search=True),
            store=store,
            work_dir=f"{d}/chat",
            llm=llm,
            embedder=tiny_embedder,
            dense_sampler=fake_dense_sampler,
            frame_qa_fn=fake_qa,
        )
        assert r3.used_deep_search is True
        assert "slow" in (r3.warning or "").lower()
        assert "[v1, 0.0-1.0]" in r3.answer
