"""JSON-file storage: one file per object so every output is traceable."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Type, TypeVar
from pydantic import BaseModel

from app.schemas import Video

T = TypeVar("T", bound=BaseModel)


class JsonStore:
    """Layout: <root>/<kind>/<id>.json  (kinds: videos, audio, visual, context, groups...)."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    def _path(self, kind: str, obj_id: str) -> Path:
        return self.root / kind / f"{obj_id}.json"

    def save(self, kind: str, obj_id: str, obj: BaseModel | List[BaseModel]) -> Path:
        """Atomically write a model (or list of models) as JSON."""
        path = self._path(kind, obj_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = (
            [o.model_dump(mode="json") for o in obj]
            if isinstance(obj, list)
            else obj.model_dump(mode="json")
        )
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return path

    def load(self, kind: str, obj_id: str, model: Type[T]) -> Optional[T]:
        path = self._path(kind, obj_id)
        if not path.exists():
            return None
        return model.model_validate_json(path.read_text(encoding="utf-8"))

    def load_list(self, kind: str, obj_id: str, model: Type[T]) -> List[T]:
        path = self._path(kind, obj_id)
        if not path.exists():
            return []
        return [model.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]

    def list_ids(self, kind: str) -> List[str]:
        d = self.root / kind
        return sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

    # convenience for videos
    def save_video(self, v: Video) -> Path:
        return self.save("videos", v.id, v)

    def load_video(self, vid: str) -> Optional[Video]:
        return self.load("videos", vid, Video)

    def list_videos(self) -> List[Video]:
        return [v for i in self.list_ids("videos") if (v := self.load_video(i))]

