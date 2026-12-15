import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from app.schemas import Video, VideoStatus, VisualSegment
from app.visual import service as visual_service
from app.visual.service import analyze_visual, deduplicate_frames, sample_scene_frames
from app.visual.vlm import Qwen3VLCaptioner
from app.storage import JsonStore


def test_visual_analysis_creates_spans_captions_and_ocr():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v_vis", filename="demo.mp4", path=f"{d}/demo.mp4", duration=20.0)

        def fake_sampler(vp, od, dur):
            out = Path(od)
            out.mkdir(parents=True, exist_ok=True)
            f1 = out / "f1.jpg"
            f2 = out / "f2.jpg"
            f1.write_bytes(b"img1")
            f2.write_bytes(b"img2")
            return [(0.0, f1), (7.5, f2)]

        captions = iter(["Slide showing architecture", "Terminal running pytest"])
        ocrs = iter(["Step 1: Architecture", "2 passed in 0.12s"])

        updated, segs = analyze_visual(
            video,
            store,
            f"{d}/work",
            sampler=fake_sampler,
            captioner=lambda p: next(captions),
            ocr=lambda p: next(ocrs),
        )
        assert updated.status == VideoStatus.VISUAL_DONE
        assert len(segs) == 2
        assert segs[0].start == 0.0 and segs[0].end == 7.5
        assert segs[1].start == 7.5 and segs[1].end == 20.0
        assert "Architecture" in segs[0].ocr_text
        assert store.load_list("visual", "v_vis", VisualSegment) == segs


def test_sample_scene_frames_uses_fps_mode_vfr(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        out_dir = Path(cmd[-1]).parent
        (out_dir / "scene_0001.jpg").write_bytes(b"jpg")
        return SimpleNamespace(stderr="[Parsed_showinfo_1] pts_time:1.25 ", stdout="")

    monkeypatch.setattr(visual_service.subprocess, "run", fake_run)
    with tempfile.TemporaryDirectory() as d:
        frames = sample_scene_frames("dummy.mp4", d, duration=5.0)
        assert "-fps_mode" in captured["cmd"]
        assert "-vsync" not in captured["cmd"]
        assert len(frames) == 1 and frames[0][0] == 1.25


def test_deduplicate_frames_removes_near_duplicates():
    with tempfile.TemporaryDirectory() as d:
        f1 = Path(d) / "f1.jpg"
        f2 = Path(d) / "f2.jpg"
        f3 = Path(d) / "f3.jpg"
        Image.new("RGB", (64, 64), (120, 120, 120)).save(f1)
        Image.new("RGB", (64, 64), (121, 121, 121)).save(f2)  # near-duplicate of f1
        img3 = Image.new("RGB", (64, 64), (10, 10, 10))
        for x in range(32):
            for y in range(64):
                img3.putpixel((x, y), (240, 240, 240))
        img3.save(f3)  # structurally distinct

        kept = deduplicate_frames([(0.0, f1), (5.0, f2), (10.0, f3)], sim_threshold=0.96)
        assert [p for _, p in kept] == [f1, f3]


def test_analyze_visual_defaults_to_local_captioner_without_llm(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v_loc", filename="loc.mp4", path=f"{d}/loc.mp4", duration=10.0)
        img = Path(d) / "frame.jpg"
        Image.new("RGB", (32, 32), (0, 0, 255)).save(img)

        monkeypatch.setattr(visual_service, "local_caption_frame", lambda p: "Local caption")
        updated, segs = analyze_visual(
            video,
            store,
            f"{d}/work",
            sampler=lambda vp, od, dur: [(0.0, img)],
            ocr=lambda p: "On screen text",
            use_vlm=False,
        )
        assert updated.status == VideoStatus.VISUAL_DONE
        assert len(segs) == 1
        assert segs[0].caption == "Local caption"
        assert segs[0].ocr_text == "On screen text"


def test_qwen3vl_captioner_startup_caption_look_closer_and_unload():
    with tempfile.TemporaryDirectory() as d:
        img1 = Path(d) / "f1.jpg"
        img2 = Path(d) / "f2.jpg"
        Image.new("RGB", (64, 64), (255, 0, 0)).save(img1)
        Image.new("RGB", (64, 64), (0, 255, 0)).save(img2)

        seen = {}

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                seen["msg_parts"] = messages[0]["content"]
                return {"input_ids": torch.tensor([[1, 2, 3]])}

            def batch_decode(self, tokens, skip_special_tokens=True):
                return ["A red chart appears on screen."]

        class FakeModel:
            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3, 4, 5]])

        def fake_loader(name, in_4bit):
            seen["loaded"] = (name, in_4bit)
            return FakeProcessor(), FakeModel()

        cap = Qwen3VLCaptioner(model_name="Qwen/Qwen3-VL-8B-Instruct", loader=fake_loader)
        assert cap.load_in_4bit is True
        cap.startup_check()
        assert seen["loaded"] == ("Qwen/Qwen3-VL-8B-Instruct", True)

        txt = cap.caption_frame(img1)
        assert txt == "A red chart appears on screen."
        assert "Describe ONLY what is directly visible" in seen["msg_parts"][-1]["text"]

        ans = cap.answer_frames([img1, img2], "What color chart is shown?")
        assert ans == "A red chart appears on screen."
        assert len([p for p in seen["msg_parts"] if p["type"] == "image"]) == 2

        cap.unload()
        assert cap._model is None and cap._processor is None


def test_qwen3vl_startup_check_raises_clear_error():
    def bad_loader(name, in_4bit):
        raise OSError("Weights not found")

    cap = Qwen3VLCaptioner(model_name="Qwen/Qwen3-VL-4B-Instruct", loader=bad_loader)
    with pytest.raises(RuntimeError, match="Failed to load VLM"):
        cap.startup_check()

