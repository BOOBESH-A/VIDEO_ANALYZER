import tempfile
from types import SimpleNamespace
import numpy as np

from app.llm.client import LLMClient
from app.relations.service import detect_relationships
from app.schemas import AudioSegment, ContextItem, Source, VideoContext
from app.storage import JsonStore


def keyword_embedder(texts):
    vocab = ["python", "fastapi", "uvicorn", "cooking", "pasta", "water"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def test_relations_duplicate_unrelated_and_uncertain_threshold():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        c1 = VideoContext(
            video_id="v1",
            summary="Install FastAPI and Python.",
            items=[ContextItem(type="entity", text="FastAPI", sources=[Source(video_id="v1", start=0, end=2)])],
        )
        c2 = VideoContext(
            video_id="v2",
            summary="Install FastAPI and Python.",
            items=[ContextItem(type="entity", text="FastAPI", sources=[Source(video_id="v2", start=0, end=2)])],
        )
        c3 = VideoContext(
            video_id="v3",
            summary="Run uvicorn server after FastAPI setup.",
            items=[ContextItem(type="entity", text="FastAPI", sources=[Source(video_id="v3", start=0, end=2)])],
        )
        c4 = VideoContext(
            video_id="v4",
            summary="Boil water and cook pasta.",
            items=[ContextItem(type="topic", text="cooking pasta", sources=[Source(video_id="v4", start=0, end=3)])],
        )

        audio = {
            "v1": [AudioSegment(video_id="v1", start=0, end=2, text="Install FastAPI in Python")],
            "v2": [AudioSegment(video_id="v2", start=0, end=2, text="Install FastAPI in Python")],
            "v3": [AudioSegment(video_id="v3", start=0, end=2, text="Start uvicorn server now")],
            "v4": [AudioSegment(video_id="v4", start=0, end=3, text="Boil water for pasta")],
        }

        # Judge returns sequential for (v1, v3) and low-confidence for (v2, v3)
        responses = iter([
            '{"type": "sequential", "confidence": 0.85, "evidence_refs": ["A_W0", "B_W0"], "rationale": "v3 continues setup."}',
            '{"type": "complementary", "confidence": 0.35, "evidence_refs": ["A_W0"], "rationale": "Weak link."}',
        ])
        fake_llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))]
                        )
                    )
                )
            ),
        )

        rels = detect_relationships(
            [c1, c2, c3, c4],
            audio,
            {},
            store=store,
            llm=fake_llm,
            embedder=keyword_embedder,
            uncertain_threshold=0.55,
        )
        by_pair = {(r.video_a, r.video_b): r for r in rels}
        assert by_pair[("v1", "v2")].type == "duplicate"
        assert by_pair[("v1", "v3")].type == "sequential"
        assert len(by_pair[("v1", "v3")].evidence) == 2
        assert by_pair[("v2", "v3")].type == "uncertain"  # below 0.55 threshold
        assert by_pair[("v1", "v4")].type == "unrelated"
        assert store.load_list("relations", "all", type(rels[0])) == rels

