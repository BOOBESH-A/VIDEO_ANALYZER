import tempfile
from pathlib import Path
import numpy as np

from app.schemas import ClipIndexMeta
from app.storage import JsonStore
from app.visual.clip_index import (
    ClipFrameIndex,
    build_dense_clip_index,
    search_clip_frames,
)


def test_dense_clip_index_builds_persists_and_searches():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)

        def fake_dense_sampler(vp, od, fps, dur):
            out = Path(od)
            out.mkdir(parents=True, exist_ok=True)
            frames = []
            for i in range(4):
                p = out / f"dense_{i:06d}.jpg"
                p.write_bytes(b"img")
                frames.append((float(i), float(i + 1), p))
            return frames

        def fake_img_encoder(paths):
            # Frame 2 (2.0-3.0s) points along axis 1; others along axis 0
            vecs = np.zeros((len(paths), 4), dtype=np.float32)
            for i in range(len(paths)):
                vecs[i, 1 if i == 2 else 0] = 1.0
            return vecs

        def fake_text_encoder(q):
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        idx = build_dense_clip_index(
            video_id="v_clip",
            video_path="dummy.mp4",
            work_dir=f"{d}/work",
            store=store,
            duration=4.0,
            fps=1.0,
            sampler=fake_dense_sampler,
            image_encoder=fake_img_encoder,
        )
        assert idx.meta.frame_count == 4
        assert idx.meta.frames[2].start == 2.0 and idx.meta.frames[2].end == 3.0
        assert ClipFrameIndex.exists_in_store("v_clip", store)
        assert store.load("clip_index", "v_clip", ClipIndexMeta).frame_count == 4
        # Temp dense JPEGs cleaned up
        assert not (Path(d) / "work" / "v_clip_dense").exists()

        hits = search_clip_frames(
            ["v_clip"], "red chart", store=store, top_k=2, text_encoder=fake_text_encoder
        )
        assert len(hits) == 2
        assert hits[0][0].start == 2.0 and hits[0][0].end == 3.0
        assert hits[0][1] > 0.99
