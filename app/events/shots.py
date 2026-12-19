"""Shot cut detection and replay flagging so repeated moments aren't double-counted."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from app.config import resolve_media_binary
from app.schemas import ShotSegment

_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")

CutDetectorFn = Callable[[str | Path, float], List[float]]
ShotFrameSamplerFn = Callable[[str | Path, str | Path, float, float], Optional[Path]]


def detect_shot_cuts(video_path: str | Path, scene_threshold: float = 0.35) -> List[float]:
    """Detect camera cut timestamps in seconds using FFmpeg's scene filter."""
    try:
        proc = subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"select='gt(scene,{scene_threshold})',showinfo",
                "-fps_mode",
                "vfr",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        return sorted({float(m.group(1)) for m in _PTS_RE.finditer(proc.stderr)})
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []


def _sample_mid_frame(
    video_path: str | Path,
    out_dir: str | Path,
    start: float,
    end: float,
) -> Optional[Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    mid = max(0.0, 0.5 * (start + end))
    out_path = dest / f"shot_{mid:.2f}.jpg"
    try:
        subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-ss",
                f"{mid:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return out_path if out_path.exists() else None
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _shot_fingerprint(image_path: Optional[Path]) -> Optional[np.ndarray]:
    if image_path is None or not image_path.exists():
        return None
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            gray = img.convert("L").resize((24, 24))
            vec = np.asarray(gray, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 0 else vec
    except Exception:
        return None


def detect_shots_and_replays(
    video_id: str,
    video_path: str | Path,
    duration: float,
    work_dir: str | Path,
    scene_threshold: float = 0.35,
    replay_sim_threshold: float = 0.90,
    cut_detector: CutDetectorFn = detect_shot_cuts,
    mid_sampler: ShotFrameSamplerFn = _sample_mid_frame,
) -> List[ShotSegment]:
    """Split video into shots and flag likely replays by comparing shot fingerprints."""
    cuts = [c for c in cut_detector(video_path, scene_threshold) if 0.5 < c < max(0.5, duration - 0.5)]
    boundaries = [0.0] + cuts + [max(0.0, float(duration))]

    shot_dir = Path(work_dir) / f"{video_id}_shots"
    shots: List[ShotSegment] = []
    fingerprints: List[Tuple[str, Optional[np.ndarray]]] = []

    try:
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            if end <= start:
                continue
            sid = f"shot_{i:03d}"
            frame = mid_sampler(video_path, shot_dir, start, end)
            fp = _shot_fingerprint(frame)

            is_replay = False
            replay_of: Optional[str] = None
            best_sim = 0.0
            if fp is not None:
                for prev_id, prev_fp in fingerprints:
                    if prev_fp is None:
                        continue
                    sim = float(np.dot(fp, prev_fp))
                    if sim > best_sim:
                        best_sim = sim
                        if sim >= replay_sim_threshold:
                            is_replay = True
                            replay_of = prev_id

            shots.append(
                ShotSegment(
                    video_id=video_id,
                    start=start,
                    end=end,
                    shot_id=sid,
                    is_replay=is_replay,
                    replay_of=replay_of,
                    similarity=round(max(0.0, min(1.0, best_sim)), 4),
                )
            )
            fingerprints.append((sid, fp))
    finally:
        if shot_dir.exists():
            shutil.rmtree(shot_dir, ignore_errors=True)

    return shots
