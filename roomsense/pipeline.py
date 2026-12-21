import os
import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np

from .annotated import (
    AnnotatedVideo,
    TrackOverlay,
    annotated_path,
    export_video,
    save_snapshot_image,
    snapshot_path,
)
from .attributes import GARMENT_PROMPTS, PROMPTS, Apparel, TrainedApparel, regions
from .database import DatabaseError, configured_url, save_analysis
from .garments import ParsedApparel
from .output import Window, write_atomic
from .peak import select_coarse_window
from .posture_image import VisualPosture
from .tracking import Counter, Detector
from .types import CLASSES, EPS, Sample
from .video import (
    EPOCH,
    coarse_keyframe_samples,
    file_samples,
    live_samples,
    video_duration,
    window_samples,
)


def digest(path):
    with Path(path).open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Pipeline:
    def __init__(self, cfg, device):
        # Ultralytics reads these variables during import.
        cache = Path(".cache/ultralytics").resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        import torch

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.cfg = cfg
        self.detector = Detector(cfg, device)
        self.apparel: Apparel | TrainedApparel | ParsedApparel
        if cfg.classifier_weights:
            self.apparel = TrainedApparel(cfg.classifier_weights, device)
            apparel_ids = {g: p.name + ":" + digest(p) for g, p in cfg.classifier_weights.items()}
        else:
            prompts = GARMENT_PROMPTS if cfg.garment_parser_weights else PROMPTS
            self.apparel = Apparel(cfg.attribute_weights, device, prompts)
            clip_id = cfg.attribute_weights.name + ":" + digest(cfg.attribute_weights / "model.safetensors")
            apparel_ids = dict.fromkeys(("upper", "lower", "footwear"), clip_id)
            if cfg.garment_parser_weights:
                path = cfg.garment_parser_weights
                self.apparel = ParsedApparel(path, device, self.apparel)
                parser_id = path.name + ":" + digest(path / "model.safetensors")
                joint = parser_id + "+" + clip_id
                apparel_ids = {"upper": joint, "lower": parser_id, "footwear": joint}
        self.models = {
            "pose": cfg.pose_weights.name + ":" + digest(cfg.pose_weights),
            "tracker": cfg.tracker,
            **apparel_ids,
        }
        self.posture = None
        if cfg.pose.visual_weights:
            path = cfg.pose.visual_weights
            self.posture = VisualPosture(path, device)
            self.models["visual_posture"] = path.name + ":" + digest(path / "model.safetensors")
        self.last_run_meta: dict = {}

    def predict_clothing(self, image, detection, crops=None):
        threshold = self.cfg.count.kpt_conf
        if isinstance(self.apparel, ParsedApparel):
            return self.apparel.predict_person(image, detection, threshold, self.cfg.attributes)
        if crops is None:
            crops = regions(image, detection, self.cfg.attributes, threshold)
        return self.apparel.predict(crops)

    def predict_clothing_batch(self, image, detections):
        if not detections:
            return []
        threshold = self.cfg.count.kpt_conf
        if isinstance(self.apparel, ParsedApparel):
            return self.apparel.predict_batch(image, detections, threshold, self.cfg.attributes)
        if hasattr(self.apparel, "predict_batch"):
            crops_list = [regions(image, d, self.cfg.attributes, threshold) for d in detections]
            return self.apparel.predict_batch(crops_list)
        return [self.predict_clothing(image, d) for d in detections]

    def _coarse_scan(
        self, path: Path, step_s: float | None = None, *, batch_size: int = 8
    ) -> tuple[list[tuple[float, int]], float, float | None]:
        counter = Counter(self.cfg)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = 4
            duration = video_duration(container, stream)
            if step_s is not None:
                effective_step = max(0.5, float(step_s))
            elif duration is not None and duration <= 45.0:
                effective_step = 2.0
            elif duration is not None and duration <= 300.0:
                effective_step = 3.0
            else:
                effective_step = 5.0

            scan_info: dict[str, float] = {}
            samples = self._count_event_stream(
                coarse_keyframe_samples(container, stream, effective_step, scan_info),
                counter,
                batch_size=batch_size,
            )
            final_duration = max(duration or 0.0, scan_info.get("end", 0.0))
            origin_pts = scan_info.get("origin_pts")

        min_expected = max(3, int(final_duration / max(effective_step * 4.0, 15.0)))
        if final_duration > 20.0 and len(samples) < min_expected:
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                stream.codec_context.thread_count = 4
                fallback_info: dict[str, float] = {}
                samples = self._count_event_stream(
                    file_samples(container, stream, 1.0 / effective_step, fallback_info),
                    counter,
                    batch_size=batch_size,
                )
                final_duration = max(final_duration, fallback_info.get("end", 0.0))
        return samples, final_duration, origin_pts

    def _count_event_stream(self, events, counter: Counter, *, batch_size: int = 8) -> list[tuple[float, int]]:
        samples: list[tuple[float, int]] = []
        pending_t: list[float] = []
        pending_img: list[np.ndarray] = []

        def flush_batch():
            if not pending_img:
                return
            batches = self.detector.detect_coarse_batch(pending_img, imgsz=640, conf=0.2)
            for t_val, dets in zip(pending_t, batches):
                samples.append((t_val, sum(1 for d in dets if counter.accepts(d))))
            pending_t.clear()
            pending_img.clear()

        for event in events:
            if event.image is None:
                continue
            pending_t.append(event.time)
            pending_img.append(event.image)
            if len(pending_img) >= batch_size:
                flush_batch()
        flush_batch()
        return samples

    def process(
        self,
        source,
        out,
        window_s=None,
        origin=None,
        *,
        json_only=False,
        fast_peak=False,
        snapshot_only=False,
        peak_window_s: float = 12.0,
        coarse_step_s: float | None = None,
        max_votes: int | None = None,
    ):
        self.detector.reset()
        self.counter = Counter(self.cfg, self.posture)
        self.last_run_meta = {}
        live = str(source).lower().startswith(("rtsp://", "rtsps://"))
        cfg = self.cfg
        if live:
            origin = origin or datetime.now(UTC)
            events = live_samples(source, cfg.process_fps)
            return self.consume(
                events,
                out / cfg.camera_id,
                origin,
                window_s or cfg.window_s,
                {},
                cfg.process_fps,
                live,
                max_votes=max_votes,
            )
        path = Path(source)
        total_started = perf_counter()
        coarse_elapsed = 0.0
        coarse_samples: list[tuple[float, int]] = []
        coarse_peak_count: int | None = None
        coarse_peak_time: float | None = None
        clip_start = 0.0
        clip_end: float | None = None
        origin_pts: float | None = None
        duration_s: float | None = None
        used_two_pass = False

        if fast_peak and window_s is None:
            with av.open(str(path)) as probe:
                duration_s = video_duration(probe, probe.streams.video[0])
            if duration_s is None or duration_s > peak_window_s + 6.0:
                coarse_t0 = perf_counter()
                coarse_samples, measured_duration, origin_pts = self._coarse_scan(path, coarse_step_s)
                coarse_elapsed = perf_counter() - coarse_t0
                duration_s = max(duration_s or 0.0, measured_duration)
                if duration_s > peak_window_s + 6.0 and coarse_samples:
                    clip_start, clip_end, coarse_peak_time, coarse_peak_count = select_coarse_window(
                        coarse_samples, duration_s, peak_window_s, prefer_latest=True
                    )
                    if coarse_peak_count == 0:
                        clip_start = round(max(0.0, duration_s - peak_window_s), 3)
                        clip_end = round(duration_s, 3)
                        coarse_peak_time = round((clip_start + clip_end) / 2.0, 3)
                    used_two_pass = True
                    self.detector.reset()

        effective_max_votes = (
            max_votes if max_votes is not None else (4 if fast_peak else cfg.attributes.max_votes)
        )
        fine_started = perf_counter()
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            # Limit 4K decoder buffers on machines with many cores.
            stream.codec_context.thread_count = 4
            if duration_s is None:
                duration_s = video_duration(container, stream)
            if origin is None:
                raw_date = container.metadata.get("creation_time") or stream.metadata.get("creation_time")
                origin = datetime.fromisoformat(raw_date) if raw_date else EPOCH
                if origin.tzinfo is None:
                    origin = EPOCH
            fps = min(cfg.process_fps, float(stream.average_rate or cfg.process_fps))
            info: dict[str, float] = {}
            folder = out / path.stem
            video = annotated_path(folder, path)
            snap_file = snapshot_path(folder, path) if (snapshot_only and not json_only) else None
            skip_video = json_only or snapshot_only
            exporter = nullcontext() if skip_video else export_video(
                video, container, stream, fps, cfg.peak.max_gap_s, cfg.pose_weights.stem
            )
            with exporter as export:
                if used_two_pass and clip_end is not None:
                    events = window_samples(
                        container,
                        stream,
                        fps,
                        clip_start,
                        clip_end,
                        info,
                        origin_pts=origin_pts,
                        export=export,
                    )
                    start_at = clip_start
                else:
                    events = file_samples(container, stream, fps, info, export=export)
                    start_at = 0.0
                files = self.consume(
                    events,
                    folder,
                    origin,
                    window_s,
                    info,
                    fps,
                    export=export,
                    source_name=path.name,
                    start_s=start_at,
                    max_votes=effective_max_votes,
                    snapshot_file=snap_file,
                )
            if not skip_video:
                print(video, flush=True)
            elif snap_file is not None and snap_file.is_file():
                print(snap_file, flush=True)

        fine_elapsed = perf_counter() - fine_started
        total_elapsed = perf_counter() - total_started
        self.last_run_meta = {
            "mode": "fast_peak_two_pass" if used_two_pass else ("fast_single_pass" if fast_peak else "full"),
            "video_duration_s": round(duration_s, 3) if duration_s is not None else None,
            "coarse_samples": len(coarse_samples),
            "coarse_peak_count": coarse_peak_count,
            "coarse_peak_time_s": coarse_peak_time,
            "analyzed_range_s": (
                [round(clip_start, 3), round(clip_end, 3)]
                if used_two_pass and clip_end is not None
                else [0.0, round(info.get("end", 0.0), 3)]
            ),
            "snapshot_image_path": str(snap_file) if (snap_file is not None and snap_file.is_file()) else None,
            "annotated_video_path": str(video) if (not skip_video and video.is_file()) else None,
            "coarse_elapsed_s": round(coarse_elapsed, 3),
            "fine_elapsed_s": round(fine_elapsed, 3),
            "total_elapsed_s": round(total_elapsed, 3),
            "max_votes": effective_max_votes,
        }
        return files

    def consume(
        self,
        events,
        folder,
        origin,
        window_s,
        info,
        fps,
        live=False,
        *,
        export: AnnotatedVideo | None = None,
        source_name: str | None = None,
        start_s: float = 0.0,
        max_votes: int | None = None,
        snapshot_file: Path | None = None,
    ):
        cfg = self.cfg
        database_url = configured_url()
        window = Window(cfg, start_s)
        files: list[Path] = []
        next_end = (start_s + window_s) if window_s else float("inf")
        last_image_t = None
        started = perf_counter()
        snapshot_cache: list[tuple[float, bytes, list[TrackOverlay], int]] = []
        sample_index = 0

        def flush(end):
            doc = window.build(end, origin, self.models, fps)
            start = origin + timedelta(seconds=window.start)
            suffix = start.strftime("%Y%m%dT%H%M%S") + (
                f".{start.microsecond:06d}" if start.microsecond else ""
            )
            path = folder / f"{cfg.room_id}_{suffix}.json"
            write_atomic(doc, path)
            if snapshot_file is not None and snapshot_cache:
                target_t = window.last_snapshot_t
                if target_t is None:
                    chosen = snapshot_cache[-1]
                else:
                    chosen = min(snapshot_cache, key=lambda item: abs(item[0] - target_t))
                _, jpg_bytes, chosen_overlays, chosen_idx = chosen
                raw_buf = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if raw_buf is not None:
                    final_overlays = [
                        TrackOverlay(
                            ov.identity,
                            ov.box,
                            ov.pose,
                            ov.confirmed,
                            tuple(window.clothing(ov.identity)[group]["label"] for group in CLASSES),
                        )
                        for ov in chosen_overlays
                    ]
                    save_snapshot_image(
                        snapshot_file, raw_buf, final_overlays, cfg.pose_weights.stem, chosen_idx, fps
                    )
                snapshot_cache.clear()
            if database_url is not None:
                try:
                    save_analysis(database_url, doc, source_name=source_name)
                except DatabaseError as exc:
                    print(f"{path.name} | {exc}", file=sys.stderr, flush=True)
            print(
                f"{path} | frames={len(window.samples)} peak={doc['occupancy']['peak_count']} "
                f"status={doc['quality']['status']}",
                flush=True,
            )
            if not live:
                files.append(path)

        try:
            for event in events:
                if not window.samples and event.time < window.start:
                    window.start = event.time
                while window_s and event.time >= next_end:
                    if event.warning:
                        window.warnings.add(event.warning)
                    flush(next_end)
                    window = Window(cfg, next_end, window.tail(next_end))
                    next_end += window_s
                if event.warning:
                    window.warnings.add(event.warning)
                    self.detector.reset()
                    self.counter.active.clear()
                    continue
                if last_image_t is not None and event.time - last_image_t > cfg.peak.max_gap_s + EPS:
                    window.warnings.add("sample_gap")
                    self.detector.reset()
                    self.counter.active.clear()
                last_image_t = event.time
                image = event.image
                people, visible = self.counter.update(event.time, self.detector.detect(image), image)
                need_ids = [
                    identity
                    for identity in visible
                    if window.needs_clothing(identity, event.time, max_votes=max_votes)
                ]
                if need_ids:
                    predictions = self.predict_clothing_batch(
                        image, [visible[identity] for identity in need_ids]
                    )
                    for identity, prediction in zip(need_ids, predictions):
                        window.record_clothing(event.time, identity, prediction)
                luma = cv2.cvtColor(
                    cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                ).mean()
                provisional = {
                    tr.id: tr.pose
                    for tr in self.counter.active.values()
                    if tr.last == event.time and tr.last - tr.since < cfg.count.min_track_age_s - EPS
                }
                if export is not None or snapshot_file is not None:
                    confirmed = {person.id: person.pose for person in people if person.visible}
                    overlays = []
                    for identity, detection in visible.items():
                        clothing = window.clothing(identity)
                        overlays.append(
                            TrackOverlay(
                                identity,
                                detection.box,
                                confirmed.get(identity, provisional.get(identity, "unknown")),
                                identity in confirmed,
                                tuple(clothing[group]["label"] for group in CLASSES),
                            )
                        )
                    if export is not None:
                        export.observe(event.time, overlays)
                    if snapshot_file is not None:
                        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok:
                            snapshot_cache.append((event.time, encoded.tobytes(), overlays, sample_index))
                sample_index += 1
                window.samples.append(
                    Sample(event.time, people, bool(luma < cfg.quality.dark_luma), provisional)
                )
        except KeyboardInterrupt:
            if not live:
                raise
            info["end"] = perf_counter() - started
            window.warnings.add("stream_stopped")
        end = info.get("end", window.start)
        while window_s and end > next_end + EPS:
            flush(next_end)
            window = Window(cfg, next_end, window.tail(next_end))
            next_end += window_s
        if end > window.start + EPS:
            flush(end)
        print(f"elapsed={perf_counter() - started:.2f}s device={self.device}", flush=True)
        return files
