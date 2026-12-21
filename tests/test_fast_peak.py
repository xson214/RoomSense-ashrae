from fractions import Fraction

import av
import numpy as np
import pytest

from roomsense.config import load_config
from roomsense.output import Window, validate
from roomsense.peak import select_coarse_window
from roomsense.pipeline import Pipeline
from roomsense.types import CLASSES, Detection


def make_synthetic_video(path, duration_s: float, fps: int = 5):
    """Create a lightweight synthetic H.264 MP4 whose brightness encodes frame timestamp."""
    with av.open(str(path), "w") as movie:
        stream = movie.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.gop_size = fps * 2  # keyframe every 2 seconds
        total_frames = round(duration_s * fps)
        for idx in range(total_frames):
            t = idx / fps
            # Encode second index in blue channel (clamped) so mock detector knows timestamp.
            val = min(255, int(t))
            image = np.full((96, 160, 3), val, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.time_base = stream.codec_context.time_base
            frame.pts = round(t * 1000)
            movie.mux(stream.encode(frame))
        movie.mux(stream.encode())


def _fake_person(track_id: int, x_offset: int = 0) -> Detection:
    pts = np.column_stack((np.full((17, 2), 45 + x_offset), np.ones(17)))
    return Detection(track_id, (10 + x_offset, 10, 60 + x_offset, 80), 0.9, pts)


def test_select_coarse_window_prefers_longest_and_latest_peak():
    # Two plateaus of equal length at count=5: t=12..18 and t=78..84 inside a 120s video.
    samples = [(t * 3.0, 2) for t in range(40)]
    for i in (4, 5, 6, 26, 27, 28):
        samples[i] = (samples[i][0], 5)
    # Single-frame glitch at count=9 should be smoothed out by 3-point median.
    samples[15] = (samples[15][0], 9)

    start, end, peak_t, peak_n = select_coarse_window(samples, 120.0, window_s=12.0, prefer_latest=True)
    assert peak_n == 5
    assert 78.0 <= peak_t <= 84.0
    assert end - start == pytest.approx(12.0, abs=0.01)
    assert start <= peak_t <= end


def test_select_coarse_window_clamps_near_edges_and_short_video():
    start, end, _, _ = select_coarse_window([(0.0, 3), (3.0, 3), (6.0, 1)], 10.0, window_s=12.0)
    assert (start, end) == (0.0, 10.0)

    samples = [(t * 3.0, 4 if t <= 2 else 1) for t in range(20)]
    start, end, _, peak_n = select_coarse_window(samples, 60.0, window_s=12.0)
    assert peak_n == 4
    assert start == 0.0 and end == 12.0


def test_window_clothing_early_stop():
    cfg = load_config()
    window = Window(cfg, 0.0)
    calls = 0

    def predict():
        nonlocal calls
        calls += 1
        return {group: (labels[0], 0.9) for group, labels in CLASSES.items()}

    for sec in range(15):
        window.observe(float(sec), 1, predict, max_votes=4)

    assert calls == 4
    assert window.clothing(1)["upper"]["label"] == "short_sleeve"


def test_fast_peak_two_pass_and_snapshot_only(tmp_path):
    source = tmp_path / "demo_30s.mp4"
    make_synthetic_video(source, duration_s=30.0, fps=5)

    cfg = load_config()
    cfg.count.min_track_age_s = 0.4
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.cfg, pipeline.models, pipeline.device = cfg, {}, "cpu"
    pipeline.posture = None
    pipeline.last_run_meta = {}
    clothing_calls = 0

    class MockApparel:
        def predict_batch(self, crops_list):
            nonlocal clothing_calls
            clothing_calls += len(crops_list)
            return [{group: (labels[0], 0.85) for group, labels in CLASSES.items()} for _ in crops_list]

        def predict(self, crops):
            return self.predict_batch([crops])[0]

    def dets_for_frame(image):
        sec = int(image[0, 0, 0])
        if 18 <= sec <= 24:
            return [_fake_person(1, 0), _fake_person(2, 50)]
        return [_fake_person(1, 0)]

    fine_calls = 0

    class MockDetector:
        def reset(self):
            pass

        def detect_coarse_batch(self, frames, *, imgsz=640, conf=0.2):
            return [dets_for_frame(f) for f in frames]

        def detect(self, frame):
            nonlocal fine_calls
            fine_calls += 1
            return dets_for_frame(frame)

    pipeline.detector = MockDetector()
    pipeline.apparel = MockApparel()

    out = tmp_path / "out"
    files = pipeline.process(source, out, fast_peak=True, snapshot_only=True, peak_window_s=10.0)
    assert len(files) == 1
    assert pipeline.last_run_meta["mode"] == "fast_peak_two_pass"
    # Fine pass ran only on ~10s (~50 frames), far less than the full 30s (150 frames).
    assert fine_calls <= 60
    # Early-stop capped clothing calls (~4 per track = ~8 calls instead of ~20+).
    assert clothing_calls <= 12

    doc = __import__("json").loads(files[0].read_text(encoding="utf-8"))
    validate(doc)
    assert doc["occupancy"]["peak_count"] == 2
    snap_img = out / "demo_30s" / "demo_30s_snapshot.jpg"
    assert snap_img.is_file() and snap_img.stat().st_size > 0
    assert not list(out.rglob("*.mp4"))
