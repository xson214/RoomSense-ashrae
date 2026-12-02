from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest

from roomsense.config import load_config
from roomsense.pipeline import Pipeline
from roomsense.types import Detection
from roomsense.video import file_samples, live_samples


def fake_frame(t):
    return SimpleNamespace(
        time=t, time_base=Fraction(1, 1000), duration=40, to_ndarray=lambda format: "decoded"
    )


def test_variable_rate_uses_pts():
    frames = [fake_frame(t) for t in (5, 5.04, 5.19, 5.22, 5.4, 5.47, 5.62)]
    stream = SimpleNamespace(average_rate=25)
    info = {}
    samples = list(file_samples(SimpleNamespace(decode=lambda stream: frames), stream, 5, info))
    assert [round(s.time, 2) for s in samples] == [0, 0.22, 0.4, 0.62]
    assert round(info["end"], 2) == 0.66


def test_live_reconnects_and_resumes(monkeypatch):
    from roomsense import video

    clock = iter([0, 5, 6])
    monkeypatch.setattr(video, "monotonic", lambda: next(clock))
    monkeypatch.setattr(video, "sleep", lambda _: None)
    attempts = []

    @contextmanager
    def open_camera(source, **options):
        attempts.append(options)
        if len(attempts) == 1:
            raise OSError("interrupted")
        yield SimpleNamespace(decode=lambda video: [fake_frame(0)])

    monkeypatch.setattr(video.av, "open", open_camera)
    events = live_samples("rtsp://example", 5)
    assert next(events).warning == "stream_disconnected"
    assert next(events).image == "decoded"
    events.close()
    assert len(attempts) == 2


def test_export_retains_frame_timing_and_drops_lost_boxes(tmp_path):
    source = tmp_path / "recording.mp4"
    with av.open(str(source), "w") as movie:
        stream = movie.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for pts in (0, 70, 180, 230, 410, 450):
            image = np.full((96, 160, 3), 128, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.time_base = stream.codec_context.time_base
            frame.pts = pts
            movie.mux(stream.encode(frame))
        movie.mux(stream.encode())

    points = np.column_stack((np.full((17, 2), 45), np.ones(17)))
    detection = Detection(42, (20, 25, 90, 80), 0.9, points)
    cfg = load_config()
    cfg.count.min_track_age_s = 0
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.cfg, pipeline.models, pipeline.device = cfg, {}, "cpu"
    pipeline.posture = None
    pipeline.apparel = SimpleNamespace(predict=lambda crops: {})

    def process(folder, *, json_only=False):
        results = iter(([detection], [], []))
        pipeline.detector = SimpleNamespace(reset=lambda: None, detect=lambda image: next(results))
        return pipeline.process(source, folder, window_s=0.25, json_only=json_only)

    out = tmp_path / "out"
    files = process(out)
    assert len(files) == 3
    [exported] = list((out / "recording").glob("*.mp4"))
    with av.open(str(source)) as original, av.open(str(exported)) as result:
        times = [frame.time for frame in original.decode(video=0)]
        frames = list(result.decode(video=0))
        assert [frame.time for frame in frames] == pytest.approx(times, abs=0.00001)
        for i, frame in enumerate(frames):
            crop = frame.to_ndarray(format="rgb24")[48:75, 18:24]
            red, green, blue = crop.astype(int).transpose(2, 0, 1)
            has_box = bool(np.any((blue - red > 35) & (green - red > 20)))
            assert has_box == (i < 3)
    summary = tmp_path / "summary"
    assert len(process(summary, json_only=True)) == 3
    assert not list(summary.rglob("*.mp4"))
