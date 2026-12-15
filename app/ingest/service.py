"""Ingestion: validate uploads, persist files, probe duration, record per-video status.

One bad file never blocks the others: failures are recorded on that Video
(status=FAILED, error=reason) and ingestion continues.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from typing import Callable, Iterable, List, Tuple

from app.config import resolve_media_binary
from app.schemas import Video, VideoStatus
from app.storage import JsonStore

ALLOWED_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
MAX_BYTES = 2 * 1024**3  # 2 GiB per file
MAX_DURATION_S = 4 * 3600

ProbeFn = Callable[[str], float]


class IngestError(Exception):
    """Raised for a validation problem with a single upload."""


def probe_duration(path: str) -> float:
    """Return media duration in seconds using ffprobe. Raises IngestError if unreadable."""
    try:
        out = subprocess.run(
            [
                resolve_media_binary("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
        return float(json.loads(out)["format"]["duration"])
    except FileNotFoundError as e:
        raise IngestError("ffprobe not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, KeyError, ValueError, subprocess.TimeoutExpired) as e:
        raise IngestError("file is not a readable video") from e


def _new_id() -> str:
    return "v" + uuid.uuid4().hex[:8]


def ingest_file(
    filename: str,
    data: bytes,
    store: JsonStore,
    upload_dir: str | Path,
    probe: ProbeFn = probe_duration,
) -> Video:
    """Validate and persist one upload; always returns a Video (maybe FAILED)."""
    video = Video(id=_new_id(), filename=filename, path="")
    try:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise IngestError(f"unsupported extension '{ext}'")
        if not data:
            raise IngestError("file is empty")
        if len(data) > MAX_BYTES:
            raise IngestError("file too large")

        video.size_bytes = len(data)
        video.sha256 = hashlib.sha256(data).hexdigest()
        dest = Path(upload_dir) / f"{video.id}{ext}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        video.path = str(dest)

        video.duration = probe(video.path)
        if video.duration <= 0:
            raise IngestError("video has zero duration")
        if video.duration > MAX_DURATION_S:
            raise IngestError("video longer than 4 hours")
    except IngestError as e:
        video.status, video.error = VideoStatus.FAILED, str(e)
    except Exception as e:  # unexpected: still isolate to this video
        video.status, video.error = VideoStatus.FAILED, f"unexpected error: {e}"
    store.save_video(video)
    return video


def ingest_many(
    files: Iterable[Tuple[str, bytes]],
    store: JsonStore,
    upload_dir: str | Path,
    probe: ProbeFn = probe_duration,
) -> List[Video]:
    """Ingest several uploads independently."""
    return [ingest_file(n, d, store, upload_dir, probe) for n, d in files]

