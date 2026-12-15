"""FastAPI entrypoint. Run: uvicorn app.main:app --reload"""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.chat.service import answer_question
from app.config import settings
from app.ingest.service import ingest_many
from app.pipeline import run_full_pipeline
from app.schemas import (
    AudioSegment,
    ChatRequest,
    ChatResponse,
    Group,
    GroupExplanation,
    Relationship,
    Video,
    VideoContext,
    VisualSegment,
)
from app.storage import JsonStore

app = FastAPI(title="MVCU - Multi-Video Context Understanding")
store = JsonStore(settings.data_dir)
UPLOAD_DIR = f"{settings.data_dir}/uploads"
WORK_DIR = f"{settings.data_dir}/work"

_JOB_LOCK = threading.Lock()
_JOB_STATE: Dict[str, Any] = {
    "status": "idle",  # idle | running | done | error
    "message": "",
    "error": None,
    "summary": None,
}


class AnalyzeRequest(BaseModel):
    video_ids: Optional[List[str]] = None


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/upload", response_model=List[Video])
async def upload(files: List[UploadFile] = File(...)) -> List[Video]:
    """Multi-file upload. Returns per-video status (some may be FAILED)."""
    payload = [(f.filename or "unnamed", await f.read()) for f in files]
    return ingest_many(payload, store, UPLOAD_DIR)


@app.get("/videos", response_model=List[Video])
def list_videos() -> List[Video]:
    return store.list_videos()


@app.get("/videos/{video_id}", response_model=Video)
def get_video(video_id: str) -> Video:
    v = store.load_video(video_id)
    if v is None:
        raise HTTPException(404, "video not found")
    return v


@app.delete("/videos/{video_id}")
def delete_video(video_id: str) -> Dict[str, str]:
    v = store.load_video(video_id)
    if v is None:
        raise HTTPException(404, "video not found")
    if v.path:
        Path(v.path).unlink(missing_ok=True)
    for kind in ("videos", "audio", "visual", "context"):
        store._path(kind, video_id).unlink(missing_ok=True)
    frame_dir = Path(WORK_DIR) / "visual" / f"{video_id}_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir, ignore_errors=True)
    return {"deleted": video_id}


@app.get("/videos/{video_id}/media")
def get_video_media(video_id: str) -> FileResponse:
    v = store.load_video(video_id)
    if v is None or not v.path or not Path(v.path).exists():
        raise HTTPException(404, "video media not found")
    return FileResponse(v.path, filename=v.filename)


@app.get("/videos/{video_id}/segments")
def get_video_segments(video_id: str) -> Dict[str, Any]:
    v = store.load_video(video_id)
    if v is None:
        raise HTTPException(404, "video not found")
    return {
        "video": v,
        "audio": store.load_list("audio", video_id, AudioSegment),
        "visual": store.load_list("visual", video_id, VisualSegment),
        "context": store.load("context", video_id, VideoContext),
    }


def _run_background_job(vid_ids: Optional[List[str]]) -> None:
    def _progress(msg: str) -> None:
        with _JOB_LOCK:
            _JOB_STATE["message"] = msg

    try:
        # Clear stale group/explanation files before writing fresh clustering.
        for kind in ("groups", "explanations"):
            d = store.root / kind
            if d.exists():
                for p in d.glob("*.json"):
                    p.unlink(missing_ok=True)

        result = run_full_pipeline(
            store=store,
            work_dir=WORK_DIR,
            video_ids=vid_ids,
            progress_cb=_progress,
        )
        with _JOB_LOCK:
            _JOB_STATE["status"] = "done"
            _JOB_STATE["message"] = "Completed"
            _JOB_STATE["error"] = None
            _JOB_STATE["summary"] = {
                "video_count": len(result["videos"]),
                "relationship_count": len(result["relationships"]),
                "group_count": len(result["groups"]),
                "llm_calls": result.get("llm_calls", {}),
                "total_llm_calls": result.get("total_llm_calls", 0),
            }
    except Exception as exc:
        with _JOB_LOCK:
            _JOB_STATE["status"] = "error"
            _JOB_STATE["error"] = str(exc)
            _JOB_STATE["message"] = f"Failed: {exc}"


@app.post("/analyze")
def analyze(
    req: Optional[AnalyzeRequest] = None,
    sync: bool = Query(default=False),
) -> Dict[str, Any]:
    """Start multi-video analysis in the background (or run synchronously if ?sync=true)."""
    vid_ids = req.video_ids if req else None
    if sync:
        result = run_full_pipeline(store=store, work_dir=WORK_DIR, video_ids=vid_ids)
        return {
            "status": "done",
            "video_count": len(result["videos"]),
            "relationship_count": len(result["relationships"]),
            "groups": result["groups"],
        }

    with _JOB_LOCK:
        if _JOB_STATE["status"] == "running":
            return dict(_JOB_STATE)
        _JOB_STATE["status"] = "running"
        _JOB_STATE["message"] = "Starting pipeline..."
        _JOB_STATE["error"] = None
        _JOB_STATE["summary"] = None

    t = threading.Thread(target=_run_background_job, args=(vid_ids,), daemon=True)
    t.start()
    return dict(_JOB_STATE)


@app.get("/analyze/status")
def analyze_status() -> Dict[str, Any]:
    with _JOB_LOCK:
        return dict(_JOB_STATE)


@app.get("/relationships", response_model=List[Relationship])
def list_relationships() -> List[Relationship]:
    return store.load_list("relations", "all", Relationship)


@app.get("/groups", response_model=List[Group])
def list_groups() -> List[Group]:
    return [g for gid in store.list_ids("groups") if (g := store.load("groups", gid, Group))]


@app.get("/groups/{group_id}")
def get_group_detail(group_id: str) -> Dict[str, Any]:
    grp = store.load("groups", group_id, Group)
    if grp is None:
        raise HTTPException(404, "group not found")
    explanation = store.load("explanations", group_id, GroupExplanation)
    all_rels = store.load_list("relations", "all", Relationship)
    gset = set(grp.video_ids)
    rels = [r for r in all_rels if r.video_a in gset and r.video_b in gset]
    return {"group": grp, "explanation": explanation, "relationships": rels}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Answer an evidence-grounded question over all videos, one group, or one video."""
    return answer_question(req, store=store, work_dir=f"{WORK_DIR}/chat")
