import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

from app.chat.fusion import classify_query_weights, fused_retrieve
from app.schemas import AudioSegment, ClipFrameEntry, ClipIndexMeta, Video, VisualSegment
from app.storage import JsonStore
from app.visual.clip_index import ClipFrameIndex
from app.visual.ocr import merge_ocr_spans, prepare_ocr_images, run_change_triggered_ocr


def tiny_embedder(texts):
    vocab = ["submit", "button", "diagram", "red", "database", "install"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def test_prepare_ocr_images_upscales_and_tiles():
    with tempfile.TemporaryDirectory() as d:
        small = Path(d) / "small.jpg"
        large = Path(d) / "large.jpg"
        Image.new("RGB", (640, 360), (255, 255, 255)).save(small)
        Image.new("RGB", (1920, 1080), (255, 255, 255)).save(large)

        up = prepare_ocr_images(small)
        assert len(up) == 1 and up[0].size == (1280, 720)

        tiles = prepare_ocr_images(large)
        assert len(tiles) == 4  # overlapping 2x2 tiles


def test_change_triggered_ocr_and_span_merging():
    with tempfile.TemporaryDirectory() as d:
        f_same = Path(d) / "same.jpg"
        f_diff = Path(d) / "diff.jpg"
        Image.new("RGB", (64, 64), (20, 20, 20)).save(f_same)
        img2 = Image.new("RGB", (64, 64), (240, 240, 240))
        img2.save(f_diff)

        # 15s of static screen followed by a change at t=15s
        dense_frames = [(float(i), float(i + 1), f_same) for i in range(15)]
        dense_frames.append((15.0, 16.0, f_diff))

        ocr_calls = []

        def fake_ocr(p: Path) -> str:
            ocr_calls.append(p.name)
            return "Slide 1: Login" if p == f_same else "Slide 2: Dashboard"

        spans = run_change_triggered_ocr(
            "v1", dense_frames, ocr_fn=fake_ocr, diff_threshold=0.025, refresh_interval_s=10.0
        )
        # Only called at t=0, periodic refresh at t=10, and change at t=15 (3 / 16 = 18.75%)
        assert len(ocr_calls) == 3
        assert len(spans) == 2
        assert spans[0].start == 0.0 and spans[0].end == 15.0
        assert spans[1].start == 15.0 and spans[1].end == 16.0

        # Direct span merge test (12s to 41s)
        merged = merge_ocr_spans(
            "v1",
            [(float(t), float(t + 1), "Submit Order") for t in range(12, 41)],
        )
        assert len(merged) == 1
        assert merged[0].start == 12.0 and merged[0].end == 41.0


def test_three_way_ocr_fuzzy_typo_and_query_aware_rrf():
    assert classify_query_weights('What does the "Submit" button say?')["ocr"] == 2.0
    assert classify_query_weights("Show me the red diagram")["clip"] == 2.0

    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        store.save_video(Video(id="v1", filename="ui.mp4", path="ui.mp4", duration=30.0))
        store.save(
            "audio",
            "v1",
            [AudioSegment(video_id="v1", start=0.0, end=20.0, text="Install the database.")],
        )
        # OCR has a typo ("Subrnit" instead of "Submit")
        store.save(
            "ocr",
            "v1",
            [VisualSegment(video_id="v1", start=12.0, end=25.0, caption="", ocr_text="Subrnit Form")],
        )
        store.save("visual", "v1", [])

        # Build CLIP index with frame 5 matching "red diagram"
        import faiss

        fidx = faiss.IndexFlatIP(6)
        vecs = np.zeros((10, 6), dtype=np.float32)
        vecs[:, 4] = 1.0  # default database
        vecs[5] = np.array([0.0, 0.0, 0.707, 0.707, 0.0, 0.0], dtype=np.float32)  # diagram + red
        fidx.add(vecs)
        meta = ClipIndexMeta(
            video_id="v1",
            model_name="clip",
            fps=1.0,
            frame_count=10,
            dim=6,
            frames=[ClipFrameEntry(video_id="v1", start=float(i), end=float(i + 1)) for i in range(10)],
        )
        ClipFrameIndex(meta=meta, index=fidx).save(store)

        # Text/quote query finds OCR typo "Subrnit Form" via rapidfuzz + OCR routing
        hits_ocr = fused_retrieve(
            'What does the "Submit" button say?',
            ["v1"],
            store=store,
            embedder=tiny_embedder,
            clip_text_encoder=lambda q: np.zeros(6, dtype=np.float32),
            top_k=5,
        )
        assert hits_ocr[0][0].text == "Subrnit Form"
        assert hits_ocr[0][0].source.start == 12.0

        # Visual query boosts CLIP and surfaces frame 5 (5.0-6.0s)
        hits_vis = fused_retrieve(
            "What is in the red diagram?",
            ["v1"],
            store=store,
            embedder=tiny_embedder,
            clip_text_encoder=lambda q: np.array([0.0, 0.0, 0.707, 0.707, 0.0, 0.0], dtype=np.float32),
            top_k=5,
        )
        assert any(s.source.start == 5.0 and "CLIP" in s.ref_id for s, _ in hits_vis)
