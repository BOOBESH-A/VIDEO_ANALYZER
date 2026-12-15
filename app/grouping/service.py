"""Grouping: cluster related videos with agglomerative clustering, isolating unrelated ones."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from app.config import settings
from app.relations.service import EmbedderFn, SentenceTransformerEmbedder
from app.schemas import Group, Relationship, VideoContext
from app.storage import JsonStore

_RELATED_TYPES = {"sequential", "complementary", "duplicate", "same_topic_independent"}


def _pair_key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a < b else (b, a)


def _build_distance_matrix(
    video_ids: List[str],
    contexts: Dict[str, VideoContext],
    relationships: List[Relationship],
    embedder: EmbedderFn,
) -> np.ndarray:
    n = len(video_ids)
    texts = [
        (
            f"{contexts[v].summary} " + " ".join(it.text for it in contexts[v].items)
            if v in contexts
            else v
        )
        for v in video_ids
    ]
    vecs = embedder(texts)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    vecs = vecs / norms

    sim = np.clip(vecs @ vecs.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(dist, 0.0)

    rel_map: Dict[Tuple[str, str], Relationship] = {
        _pair_key(r.video_a, r.video_b): r for r in relationships
    }
    for i in range(n):
        for j in range(i + 1, n):
            rel = rel_map.get(_pair_key(video_ids[i], video_ids[j]))
            if rel is None:
                continue
            if rel.type == "unrelated":
                d = 1.0
            elif rel.type == "uncertain":
                d = max(dist[i, j], 0.75)
            elif rel.type in _RELATED_TYPES:
                # Blend embedding distance with relationship confidence so confident links cluster cleanly.
                rel_dist = 1.0 - rel.confidence
                d = 0.4 * dist[i, j] + 0.6 * rel_dist
            else:
                d = dist[i, j]
            dist[i, j] = dist[j, i] = float(np.clip(d, 0.0, 1.0))
    return dist


def _split_if_unrelated(
    cluster_ids: List[str],
    rel_map: Dict[Tuple[str, str], Relationship],
) -> List[List[str]]:
    """Ensure no group contains a pair explicitly judged as unrelated."""
    if len(cluster_ids) <= 1:
        return [cluster_ids]
    subgroups: List[List[str]] = []
    for vid in cluster_ids:
        placed = False
        for sg in subgroups:
            conflict = any(
                (rel := rel_map.get(_pair_key(vid, other))) is not None and rel.type == "unrelated"
                for other in sg
            )
            if not conflict:
                sg.append(vid)
                placed = True
                break
        if not placed:
            subgroups.append([vid])
    return subgroups


def group_videos(
    video_ids: List[str],
    contexts: Dict[str, VideoContext],
    relationships: List[Relationship],
    store: Optional[JsonStore] = None,
    embedder: Optional[EmbedderFn] = None,
    distance_threshold: float = settings.group_distance_threshold,
) -> List[Group]:
    """Cluster related videos using agglomerative clustering while keeping unrelated ones separate."""
    if not video_ids:
        return []

    if len(video_ids) == 1:
        groups = [Group(id="g01", video_ids=[video_ids[0]])]
        if store is not None:
            store.save("groups", groups[0].id, groups[0])
        return groups

    use_embedder = embedder or SentenceTransformerEmbedder()
    dist = _build_distance_matrix(video_ids, contexts, relationships, use_embedder)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(dist)

    buckets: Dict[int, List[str]] = defaultdict(list)
    for vid, lbl in zip(video_ids, labels):
        buckets[int(lbl)].append(vid)

    rel_map = {_pair_key(r.video_a, r.video_b): r for r in relationships}
    final_clusters: List[List[str]] = []
    for raw_cluster in buckets.values():
        final_clusters.extend(_split_if_unrelated(raw_cluster, rel_map))

    # Deterministic group ordering by earliest video_id index.
    order_idx = {vid: i for i, vid in enumerate(video_ids)}
    final_clusters.sort(key=lambda c: min(order_idx[v] for v in c))

    groups: List[Group] = []
    for idx, vids in enumerate(final_clusters, start=1):
        grp = Group(id=f"g{idx:02d}", video_ids=vids)
        groups.append(grp)
        if store is not None:
            store.save("groups", grp.id, grp)
    return groups

