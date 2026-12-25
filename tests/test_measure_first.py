import tempfile
from pathlib import Path
import numpy as np

from app.events.signals import run_measure_first_pipeline
from app.schemas import FrameSignal, TimedEvent
from app.storage import JsonStore


def test_measure_first_pipeline_detects_contact_and_takeoff_from_signals():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        # 5 native frames at 10 fps (0.0s .. 0.4s)
        frames = [(i, i * 0.1, Path(d) / f"f{i}.jpg") for i in range(5)]

        def fake_decoder(vp, od):
            return 10.0, frames

        # Frame 2 has leg + hurdle_bar mask overlap -> contact
        def fake_sam2(frs, seeds):
            out = []
            for idx, _ in enumerate(frs):
                leg = np.zeros((10, 10), dtype=bool)
                bar = np.zeros((10, 10), dtype=bool)
                bar[5:7, 5:7] = True
                if idx == 2:
                    leg[5:7, 5:7] = True
                out.append({"leg": leg, "hurdle_bar": bar})
            return out

        # Frame 4 has fast foot movement -> takeoff
        def fake_cotracker(frs, seeds):
            pts = [
                {"foot": (10.0, 50.0), "hurdle_bar": (60.0, 50.0)},
                {"foot": (12.0, 50.0), "hurdle_bar": (60.0, 50.0)},
                {"foot": (58.0, 50.0), "hurdle_bar": (65.0, 50.0)},  # near bar + bar moved
                {"foot": (80.0, 50.0), "hurdle_bar": (65.0, 50.0)},
                {"foot": (80.0, 5.0), "hurdle_bar": (65.0, 50.0)},   # 45px in 0.1s = 450 px/s -> takeoff
            ]
            return pts

        signals, events = run_measure_first_pipeline(
            video_id="v_h",
            video_path="hurdle.mp4",
            work_dir=d,
            seed_points={"foot": (10.0, 50.0), "hurdle_bar": (60.0, 50.0)},
            store=store,
            decoder=fake_decoder,
            sam2_runner=fake_sam2,
            point_tracker=fake_cotracker,
        )
        assert len(signals) == 5
        assert signals[2].leg_bar_overlap == 1.0
        assert signals[4].leg_speed == 450.0
        assert len(events) == 2
        assert events[0].action == "contact" and events[0].frame_idx == 2 and events[0].start == 0.2
        assert events[1].action == "takeoff" and events[1].frame_idx == 4 and events[1].start == 0.4
        assert store.load_list("signals", "v_h", FrameSignal) == signals
        assert store.load_list("events", "v_h", TimedEvent) == events
