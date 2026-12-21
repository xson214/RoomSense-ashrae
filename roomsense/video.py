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


def video_duration(container, stream) -> float | None:
    if stream.duration is not None and stream.time_base is not None:
        duration = float(stream.duration * stream.time_base)
        if duration > 0:
            return duration
    if container.duration is not None:
        duration = float(container.duration / av.time_base)
        if duration > 0:
            return duration
    return None


def coarse_keyframe_samples(container, stream, step_s: float, info: dict[str, float]):
    """Decode only I-frames (keyframes) spaced by at least step_s for rapid peak scanning."""
    origin = None
    next_t = 0.0
    last_t = -1.0
    source_fps = float(stream.average_rate or 25.0)
    prev_skip = stream.codec_context.skip_frame
    stream.codec_context.skip_frame = "NONKEY"
    try:
        for index, frame in enumerate(container.decode(stream)):
            pts = float(frame.time) if frame.time is not None else None
            if pts is None:
                t = last_t + 1 / source_fps if index else 0.0
            else:
                if origin is None:
                    origin = pts
                    info["origin_pts"] = origin
                t = pts - origin
            if t < last_t - EPS:
                continue
            last_t = t
            duration = (
                float(frame.duration * frame.time_base)
                if frame.duration and frame.time_base
                else 1 / source_fps
            )
            info["end"] = max(info.get("end", 0.0), t + duration)
            if t + EPS >= next_t:
                yield Event(t, frame.to_ndarray(format="bgr24"))
                next_t = t + max(0.1, step_s)
    finally:
        stream.codec_context.skip_frame = prev_skip


def window_samples(
    container,
    stream,
    fps: float,
    start_s: float,
    end_s: float,
    info: dict[str, float],
    *,
    origin_pts: float | None = None,
    export=None,
):
    """Seek near start_s and yield sampled frames only inside [start_s, end_s]."""
    origin = origin_pts
    if start_s > 2.0:
        base_origin = origin_pts if origin_pts is not None else ((container.start_time or 0) / av.time_base)
        target_pts = max(0, int((base_origin + max(0.0, start_s - 0.5)) * av.time_base))
        try:
            container.seek(target_pts, backward=True)
        except av.FFmpegError:
            pass

    next_t = max(0.0, start_s)
    last_t = -1.0
    source_fps = float(stream.average_rate or fps)
    frames = container.decode(stream) if export is None else export.decode(container, stream)
    yielded = 0
    for index, frame in enumerate(frames):
        pts = float(frame.time) if frame.time is not None else None
        if pts is None:
            t = last_t + 1 / source_fps if index else 0.0
        else:
            if origin is None:
                origin = pts - (last_t + 1 / source_fps if index else 0.0)
                info["origin_pts"] = origin
            t = pts - origin
        if t < start_s - EPS:
            continue
        if t > end_s + EPS:
            break
        if yielded and t <= last_t:
            continue
        last_t = t
        duration = (
            float(frame.duration * frame.time_base) if frame.duration and frame.time_base else 1 / source_fps
        )
        if "start" not in info:
            info["start"] = t
        info["end"] = t + duration
        image = None
        if t + EPS >= next_t:
            image = frame.to_ndarray(format="bgr24")
            yield Event(t, image)
            yielded += 1
            next_t = start_s + (floor((t - start_s) * fps + EPS) + 1) / fps
        if export is not None:
            export.write_frame(frame, t, duration, image)
    if yielded == 0 and last_t < 0:
        raise ValueError("video contains no decodable frames in selected window")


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
