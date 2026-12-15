"""Pairwise relationship detection package."""
from app.relations.service import (
    EmbedderFn,
    SentenceTransformerEmbedder,
    detect_relationships,
)

__all__ = ["EmbedderFn", "SentenceTransformerEmbedder", "detect_relationships"]

