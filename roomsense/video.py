from dataclasses import dataclass
from datetime import UTC, datetime
from math import floor
from time import monotonic, sleep

import av

from .types import EPS

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass
class Event:
    time: float
    image: object = None
    warning: str | None = None


def file_samples(container, stream, fps, info, *, export=None):
    origin = None
    next_t = 0.0
    last_t = -1.0
    source_fps = float(stream.average_rate or fps)
    frames = container.decode(stream) if export is None else export.decode(container, stream)
    for index, frame in enumerate(frames):
        pts = float(frame.time) if frame.time is not None else None
        if pts is None:
            t = last_t + 1 / source_fps if index else 0.0
        else:
            if origin is None:
                origin = pts - (last_t + 1 / source_fps if index else 0.0)
            t = pts - origin
        if t <= last_t:
            raise ValueError("non-monotonic video timestamps")
        last_t = t
        duration = (
            float(frame.duration * frame.time_base) if frame.duration and frame.time_base else 1 / source_fps
        )
        info["end"] = t + duration
        image = None
        if t + EPS >= next_t:
            image = frame.to_ndarray(format="bgr24")
            yield Event(t, image)
            next_t = (floor(t * fps + EPS) + 1) / fps
        if export is not None:
            export.write_frame(frame, t, duration, image)
    if last_t < 0:
        raise ValueError("video contains no decodable frames")


def live_samples(source, fps):
    started = monotonic()
    next_t = 0.0
    while True:
        try:
            with av.open(source, options={"rtsp_transport": "tcp"}, timeout=(5.0, 5.0)) as container:
                for frame in container.decode(video=0):
                    t = monotonic() - started
                    if t + EPS >= next_t:
                        yield Event(t, frame.to_ndarray(format="bgr24"))
                        next_t = (floor(t * fps + EPS) + 1) / fps
        except (av.FFmpegError, OSError):
            pass
        yield Event(monotonic() - started, warning="stream_disconnected")
        sleep(1)
