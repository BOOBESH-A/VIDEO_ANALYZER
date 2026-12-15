import tempfile
from types import SimpleNamespace
import numpy as np

from app.explain.service import generate_group_explanation
from app.llm.client import LLMClient
from app.schemas import AudioSegment, ContextItem, Group, GroupExplanation, Source, VideoContext, VisualSegment
from app.storage import JsonStore


def tiny_embedder(texts):
    vocab = ["fastapi", "install", "uvicorn", "server", "route", "insert", "update", "delete"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def test_unified_explanation_retrieves_cross_video_and_cites():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g01", video_ids=["v1", "v2"], order=["v1", "v2"], order_confidence=0.9)
        contexts = {
            "v1": VideoContext(
                video_id="v1",
                summary="Install FastAPI",
                items=[ContextItem(type="topic", text="FastAPI install", sources=[Source(video_id="v1", start=0, end=3)])],
            ),
            "v2": VideoContext(
                video_id="v2",
                summary="Run uvicorn server",
                items=[ContextItem(type="topic", text="uvicorn server", sources=[Source(video_id="v2", start=0, end=4)])],
            ),
        }
        audio = {
            "v1": [AudioSegment(video_id="v1", start=0.0, end=3.0, text="Install FastAPI with pip.")],
            "v2": [AudioSegment(video_id="v2", start=0.0, end=4.0, text="Start the uvicorn server.")],
        }
        visual = {"v1": [], "v2": [VisualSegment(video_id="v2", start=0.0, end=4.0, caption="Terminal", ocr_text="uvicorn app:app")]}

        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content=(
                                            '{"claims": ['
                                            '{"text": "First, FastAPI is installed with pip", "ref_ids": ["v1_A0"]},'
                                            '{"text": "Next, the uvicorn server is started", "ref_ids": ["v2_A0", "v2_V0"]},'
                                            '{"text": "Ungrounded claim", "ref_ids": ["BAD_REF"]}'
                                            "]}"
                                        )
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
        )

        exp = generate_group_explanation(
            grp, contexts, audio, visual, store=store, llm=llm, embedder=tiny_embedder
        )
        assert len(exp.claims) == 2  # invalid ref claim dropped
        assert "[v1, 0.0-3.0]" in exp.text
        assert "[v2, 0.0-4.0]" in exp.text
        assert store.load("explanations", "g01", GroupExplanation) == exp


def test_explanation_covers_late_topics_and_preserves_title_and_sections():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g02", video_ids=["v1"], order=["v1"], order_confidence=1.0)
        contexts = {
            "v1": VideoContext(
                video_id="v1",
                summary="Covers INSERT, UPDATE, and DELETE.",
                items=[
                    ContextItem(type="topic", text="INSERT command", sources=[Source(video_id="v1", start=0, end=5)]),
                    ContextItem(type="topic", text="UPDATE command", sources=[Source(video_id="v1", start=50, end=55)]),
                    ContextItem(type="topic", text="DELETE command", sources=[Source(video_id="v1", start=100, end=105)]),
                ],
            )
        }
        audio = [
            AudioSegment(video_id="v1", start=i * 5.0, end=(i + 1) * 5.0, text=f"INSERT intro step {i}")
            for i in range(10)
        ] + [
            AudioSegment(video_id="v1", start=50.0, end=55.0, text="UPDATE existing rows with WHERE."),
            AudioSegment(video_id="v1", start=100.0, end=105.0, text="DELETE rows safely with WHERE."),
        ]

        captured_prompts = []

        def fake_create(**kw):
            captured_prompts.append(kw["messages"][1]["content"])
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"title": "SQL DML: INSERT, UPDATE, and DELETE", "claims": ['
                                '{"section": "INSERT", "text": "INSERT adds rows", "ref_ids": ["v1_A0"]},'
                                '{"section": "UPDATE", "text": "UPDATE modifies rows", "ref_ids": ["v1_A10"]},'
                                '{"section": "DELETE", "text": "DELETE removes rows", "ref_ids": ["v1_A11"]}'
                                "]}"
                            )
                        )
                    )
                ]
            )

        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))),
        )
        exp = generate_group_explanation(
            grp, contexts, {"v1": audio}, {}, store=store, llm=llm, embedder=tiny_embedder, top_k=6
        )
        assert "UPDATE existing rows" in captured_prompts[0]
        assert "DELETE rows safely" in captured_prompts[0]
        assert exp.title == "SQL DML: INSERT, UPDATE, and DELETE"
        assert [c.section for c in exp.claims] == ["INSERT", "UPDATE", "DELETE"]
        assert "### UPDATE" in exp.text and "### DELETE" in exp.text

