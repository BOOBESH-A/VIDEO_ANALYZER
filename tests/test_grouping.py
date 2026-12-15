import tempfile
import numpy as np

from app.grouping.service import group_videos
from app.schemas import ContextItem, Group, Relationship, Source, VideoContext
from app.storage import JsonStore


def tiny_embedder(texts):
    vocab = ["fastapi", "uvicorn", "pasta", "docker"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def test_grouping_clusters_related_and_separates_unrelated():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        s = lambda v: [Source(video_id=v, start=0, end=1)]
        contexts = {
            "v1": VideoContext(video_id="v1", summary="FastAPI install", items=[ContextItem(type="entity", text="FastAPI", sources=s("v1"))]),
            "v2": VideoContext(video_id="v2", summary="FastAPI uvicorn run", items=[ContextItem(type="entity", text="uvicorn", sources=s("v2"))]),
            "v3": VideoContext(video_id="v3", summary="Cooking pasta", items=[ContextItem(type="topic", text="pasta", sources=s("v3"))]),
        }
        rels = [
            Relationship(video_a="v1", video_b="v2", type="sequential", confidence=0.88),
            Relationship(video_a="v1", video_b="v3", type="unrelated", confidence=0.95),
            Relationship(video_a="v2", video_b="v3", type="unrelated", confidence=0.95),
        ]
        groups = group_videos(["v1", "v2", "v3"], contexts, rels, store=store, embedder=tiny_embedder)
        clusters = [set(g.video_ids) for g in groups]
        assert {"v1", "v2"} in clusters
        assert {"v3"} in clusters
        assert len(groups) == 2
        assert store.load("groups", groups[0].id, Group) == groups[0]

