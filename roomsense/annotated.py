from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import av
import cv2
import numpy as np

from .types import EPS, Box, iou

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL = (23, 20, 17)
TITLE = (40, 239, 255)
TEXT = (250, 250, 250)
DETAIL = (245, 220, 174)
BOX = (245, 184, 119)
TEMP_BOX = (207, 154, 191)
CLOTHING_TEXT = {
    "short_sleeve": "short sleeve",
    "long_sleeve": "long sleeve",
    "long_pants": "pants",
    "skirt_dress": "skirt/dress",
    "sandals_slippers": "sandals",
    "barefoot_socks": "bare/socks",
    "not_visible": "hidden",
}


@dataclass(frozen=True)
class TrackOverlay:
    identity: int
    box: Box
    pose: str
    confirmed: bool
    clothing: tuple[str, ...]


def annotated_path(folder: Path, source: Path) -> Path:
    return folder / f"{source.stem}_annotated.mp4"


def snapshot_path(folder: Path, source: Path) -> Path:
    return folder / f"{source.stem}_snapshot.jpg"


def save_snapshot_image(
    path: Path,
    image: np.ndarray,
    visible: list[TrackOverlay],
    model_name: str,
    frame_index: int,
    fps: float,
) -> Path:
    canvas = image.copy()
    draw_overlay(canvas, visible, model_name, frame_index, fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise OSError(f"Failed to encode snapshot image: {path}")
    path.write_bytes(encoded.tobytes())
    return path


@contextmanager
def export_video(path, source, stream, fps, max_gap_s, model_name):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix=".part", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        with av.open(str(temp), "w", format="mp4", options={"movflags": "+faststart"}) as output:
            export = AnnotatedVideo(output, source, stream, fps, max_gap_s, model_name)
            yield export
            export.finish()
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class AnnotatedVideo:
    def __init__(self, output, source, stream, fps, max_gap_s, model_name):
        self.output = output
        self.origin = (source.start_time or 0) / av.time_base
        self.video_offset: float | None = None
        self.time_base = stream.time_base or Fraction(1, 1_000_000)
        rate = stream.average_rate or Fraction(fps).limit_denominator(100_000)
        self.video = output.add_stream("libx264", rate=rate, options={"preset": "veryfast", "crf": "21"})
        self.video.codec_context.time_base = self.time_base
        self.video.codec_context.thread_count = 4
        # YUV420P, supported by Windows players, requires even dimensions.
        self.video.width = stream.width + stream.width % 2
        self.video.height = stream.height + stream.height % 2
        self.video.pix_fmt = "yuv420p"
        if stream.sample_aspect_ratio:
            self.video.codec_context.sample_aspect_ratio = stream.sample_aspect_ratio

        self.input_audio = source.streams.audio[0] if source.streams.audio else None
        self.audio = None
        if self.input_audio is not None:
            layout = "mono" if self.input_audio.channels == 1 else "stereo"
            self.audio = output.add_stream("aac", rate=48_000)
            self.audio.layout = layout
            self.resampler = av.AudioResampler(format="fltp", layout=layout, rate=48_000)
        self.max_gap_s = max_gap_s
        self.analysis_fps = fps
        self.model_name = model_name
        self.frame_index = 0
        self.last_sample = float("-inf")
        self.visible: list[TrackOverlay] = []

    def decode(self, source, stream) -> Iterator[av.VideoFrame]:
        if self.input_audio is None:
            yield from source.decode(stream)
            return
        for packet in source.demux(stream, self.input_audio):
            if packet.stream.index == stream.index:
                yield from packet.decode()
            else:
                for frame in packet.decode():
                    if frame.pts is not None and frame.time_base:
                        frame.pts -= round(self.origin / frame.time_base)
                    self.write_audio(frame)

    def write_audio(self, frame):
        assert self.audio is not None
        for converted in self.resampler.resample(frame):
            self.output.mux(self.audio.encode(converted))

    def observe(self, t: float, visible: list[TrackOverlay]) -> None:
        self.last_sample = t
        self.visible = visible

    def write_frame(self, frame: av.VideoFrame, t: float, duration: float, image: np.ndarray | None):
        if self.video_offset is None:
            self.video_offset = frame.time - self.origin if frame.time is not None else 0.0
        if image is None:
            image = frame.to_ndarray(format="bgr24")
        visible = self.visible if t - self.last_sample <= self.max_gap_s + EPS else []
        draw_overlay(image, visible, self.model_name, self.frame_index, self.analysis_fps)
        self.frame_index += 1
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame = frame.reformat(width=self.video.width, height=self.video.height, format="yuv420p")
        frame.time_base = self.time_base
        frame.pts = round((t + self.video_offset) / self.time_base)
        frame.duration = max(1, round(duration / self.time_base))
        self.output.mux(self.video.encode(frame))

    def finish(self):
        if self.audio is not None:
            self.write_audio(None)
            self.output.mux(self.audio.encode())
        self.output.mux(self.video.encode())


def draw_overlay(
    image: np.ndarray, visible: list[TrackOverlay], model_name: str, frame_index: int, fps: float
) -> None:
    height, width = image.shape[:2]
    stroke = max(1, round(height / 540))
    scale = max(0.32, height / 1390)
    pad = max(2, round(height / 220))
    occupied: list[Box] = []

    def panel(lines, requested_scale, anchor=None):
        font_scale = requested_scale
        text_width = max(cv2.getTextSize(line, FONT, font_scale, stroke)[0][0] for line, _ in lines)
        if text_width > width - 2 * pad:
            font_scale *= max(1, width - 2 * pad) / text_width
        sizes = [cv2.getTextSize(line, FONT, font_scale, stroke) for line, _ in lines]
        panel_w = min(width, max(w for (w, _), _ in sizes) + 2 * pad)
        panel_h = min(height, sum(h + base for (_, h), base in sizes) + 2 * pad)

        def rect(x, y):
            x = max(0, min(x, width - panel_w))
            y = max(0, min(y, height - panel_h))
            return (x, y, x + panel_w, y + panel_h)

        if anchor is None:
            box = rect(2 * pad, 2 * pad)
        else:
            x1, y1, x2, y2 = anchor
            above, below = y1 - panel_h - pad, y2 + pad
            positions = (
                (x1, above), (x2 - panel_w, above), (x1, below), (x2 - panel_w, below),
                (x2 + pad, y1), (x1 - panel_w - pad, y1), (x1, y1),
            )
            box = min((rect(x, y) for x, y in positions), key=lambda p: sum(iou(p, other) for other in occupied))
        occupied.append(box)
        left, top, right, bottom = box
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), PANEL, cv2.FILLED)
        y = top + pad
        for (line, color), ((_, text_h), baseline) in zip(lines, sizes):
            y += text_h
            cv2.putText(image, line, (left + pad, y), FONT, font_scale, color, stroke, cv2.LINE_AA)
            y += baseline

    boxes = []
    for track in sorted(visible, key=lambda track: track.identity):
        x1, y1, x2, y2 = (round(v) for v in track.box)
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((track, x1, y1, x2, y2))
        cv2.rectangle(image, (x1, y1), (x2, y2), PANEL, stroke * 3)
        cv2.rectangle(image, (x1, y1), (x2, y2), BOX if track.confirmed else TEMP_BOX, stroke)

    confirmed = sum(track.confirmed for track, *_ in boxes)
    hud = f"Frame {frame_index} | Seen {len(boxes)} | Confirmed {confirmed}"
    panel(
        ((model_name, TITLE), (hud, TITLE), (f"Analysis {fps:g} FPS | Clothing ON", DETAIL)),
        scale * 1.35,
    )

    for track, x1, y1, x2, y2 in boxes:
        header = f"#{track.identity} {'ok' if track.confirmed else 'tmp'} | {track.pose}"
        clothing = " / ".join(CLOTHING_TEXT.get(label, label) for label in track.clothing)
        panel(
            ((header, TEXT), (clothing, DETAIL)),
            scale,
            (x1, y1, x2, y2),
        )
