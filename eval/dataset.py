"""Small labeled multi-video evaluation dataset with ground-truth relations, groups, order, and facts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.schemas import AudioSegment, RelationType, Video, VisualSegment


@dataclass(frozen=True)
class EvalSample:
    """Complete labeled test benchmark covering all relation types and sequence cases."""

    videos: Dict[str, Video]
    audio: Dict[str, List[AudioSegment]]
    visual: Dict[str, List[VisualSegment]]
    gold_relations: Dict[Tuple[str, str], RelationType]
    gold_groups: List[List[str]]
    gold_orders: Dict[str, Optional[List[str]]]  # keyed by canonical sorted tuple string or group label
    gold_facts_by_video: Dict[str, List[str]]


def build_eval_dataset() -> EvalSample:
    """Create a 6-video labeled benchmark:
    - Group A (sequential): v1 -> v2 (FastAPI setup then running server)
    - Group B (complementary + duplicate): v3, v4 (complementary Docker setup & test) + v5 (duplicate of v3)
    - Group C (unrelated singleton): v6 (pasta cooking recipe, no speech)
    """
    videos = {
        "v1": Video(id="v1", filename="01_install_fastapi.mp4", path="v1.mp4", duration=15.0, has_speech=True),
        "v2": Video(id="v2", filename="02_run_uvicorn.mp4", path="v2.mp4", duration=18.0, has_speech=True),
        "v3": Video(id="v3", filename="docker_build_guide.mp4", path="v3.mp4", duration=20.0, has_speech=True),
        "v4": Video(id="v4", filename="docker_compose_networking.mp4", path="v4.mp4", duration=22.0, has_speech=True),
        "v5": Video(id="v5", filename="docker_build_reupload.mp4", path="v5.mp4", duration=20.0, has_speech=True),
        "v6": Video(id="v6", filename="garlic_pasta_silent.mp4", path="v6.mp4", duration=12.0, has_speech=False),
    }

    audio = {
        "v1": [
            AudioSegment(video_id="v1", start=0.0, end=7.0, text="In part one we install FastAPI using pip install fastapi.", language="en"),
            AudioSegment(video_id="v1", start=7.0, end=14.0, text="Next we create main.py with a FastAPI root endpoint.", language="en"),
        ],
        "v2": [
            AudioSegment(video_id="v2", start=0.0, end=8.0, text="Previously we installed FastAPI and wrote main.py.", language="en"),
            AudioSegment(video_id="v2", start=8.0, end=17.0, text="Now in part two we launch the uvicorn server on port 8000.", language="en"),
        ],
        "v3": [
            AudioSegment(video_id="v3", start=0.0, end=10.0, text="Write a Dockerfile starting from python:3.12-slim.", language="en"),
            AudioSegment(video_id="v3", start=10.0, end=19.0, text="Build the container image using docker build.", language="en"),
        ],
        "v4": [
            AudioSegment(video_id="v4", start=0.0, end=11.0, text="Configure docker-compose networking between API and Redis.", language="en"),
            AudioSegment(video_id="v4", start=11.0, end=21.0, text="Expose port 6379 internally for container communication.", language="en"),
        ],
        "v5": [
            AudioSegment(video_id="v5", start=0.0, end=10.0, text="Write a Dockerfile starting from python:3.12-slim.", language="en"),
            AudioSegment(video_id="v5", start=10.0, end=19.0, text="Build the container image using docker build.", language="en"),
        ],
        "v6": [],  # no speech
    }

    visual = {
        "v1": [VisualSegment(video_id="v1", start=0.0, end=14.0, caption="Terminal installing FastAPI", ocr_text="Part 1: pip install fastapi")],
        "v2": [VisualSegment(video_id="v2", start=0.0, end=17.0, caption="Terminal running uvicorn", ocr_text="Part 2: uvicorn main:app --port 8000")],
        "v3": [VisualSegment(video_id="v3", start=0.0, end=19.0, caption="Editor showing Dockerfile", ocr_text="FROM python:3.12-slim")],
        "v4": [VisualSegment(video_id="v4", start=0.0, end=21.0, caption="YAML file for compose", ocr_text="services: api, redis")],
        "v5": [VisualSegment(video_id="v5", start=0.0, end=19.0, caption="Editor showing Dockerfile", ocr_text="FROM python:3.12-slim")],
        "v6": [VisualSegment(video_id="v6", start=0.0, end=12.0, caption="Chef boiling spaghetti in a pot with garlic", ocr_text="Garlic Spaghetti")],
    }

    gold_relations: Dict[Tuple[str, str], RelationType] = {
        ("v1", "v2"): "sequential",
        ("v3", "v4"): "complementary",
        ("v3", "v5"): "duplicate",
        ("v4", "v5"): "complementary",
        ("v1", "v3"): "unrelated",
        ("v1", "v4"): "unrelated",
        ("v1", "v5"): "unrelated",
        ("v1", "v6"): "unrelated",
        ("v2", "v3"): "unrelated",
        ("v2", "v4"): "unrelated",
        ("v2", "v5"): "unrelated",
        ("v2", "v6"): "unrelated",
        ("v3", "v6"): "unrelated",
        ("v4", "v6"): "unrelated",
        ("v5", "v6"): "unrelated",
    }

    gold_groups = [
        ["v1", "v2"],
        ["v3", "v4", "v5"],
        ["v6"],
    ]

    gold_orders: Dict[str, Optional[List[str]]] = {
        "v1,v2": ["v1", "v2"],
        "v3,v4,v5": None,  # complementary/duplicate => order uncertain
        "v6": ["v6"],
    }

    gold_facts_by_video = {
        "v1": ["install fastapi using pip", "create main.py with root endpoint", "terminal installing fastapi"],
        "v2": ["launch uvicorn server on port 8000", "terminal running uvicorn"],
        "v3": ["write dockerfile from python:3.12-slim", "build container image using docker build", "editor showing dockerfile"],
        "v4": ["configure docker-compose networking between api and redis", "expose port 6379", "yaml file for compose services api redis"],
        "v5": ["write dockerfile from python:3.12-slim", "build container image using docker build", "editor showing dockerfile"],
        "v6": ["chef boiling spaghetti with garlic"],
    }

    return EvalSample(
        videos=videos,
        audio=audio,
        visual=visual,
        gold_relations=gold_relations,
        gold_groups=gold_groups,
        gold_orders=gold_orders,
        gold_facts_by_video=gold_facts_by_video,
    )

