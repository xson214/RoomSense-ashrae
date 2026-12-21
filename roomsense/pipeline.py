import os
import sys
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import av
import cv2

from .annotated import AnnotatedVideo, TrackOverlay, annotated_path, export_video
from .attributes import GARMENT_PROMPTS, PROMPTS, Apparel, TrainedApparel, regions
from .database import DatabaseError, configured_url, save_analysis
from .garments import ParsedApparel
from .output import Window, write_atomic
from .posture_image import VisualPosture
from .tracking import Counter, Detector
from .types import CLASSES, EPS, Sample
from .video import EPOCH, file_samples, live_samples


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

    def predict_clothing(self, image, detection, crops=None):
        threshold = self.cfg.count.kpt_conf
        if isinstance(self.apparel, ParsedApparel):
            return self.apparel.predict_person(image, detection, threshold, self.cfg.attributes)
        if crops is None:
            crops = regions(image, detection, self.cfg.attributes, threshold)
        return self.apparel.predict(crops)

    def process(self, source, out, window_s=None, origin=None, *, json_only=False):
        self.detector.reset()
        self.counter = Counter(self.cfg, self.posture)
        live = str(source).lower().startswith(("rtsp://", "rtsps://"))
        cfg = self.cfg
        if live:
            origin = origin or datetime.now(UTC)
            events = live_samples(source, cfg.process_fps)
            return self.consume(
                events, out / cfg.camera_id, origin, window_s or cfg.window_s, {}, cfg.process_fps, live
            )
        path = Path(source)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            # Limit 4K decoder buffers on machines with many cores.
            stream.codec_context.thread_count = 4
            if origin is None:
                raw_date = container.metadata.get("creation_time") or stream.metadata.get("creation_time")
                origin = datetime.fromisoformat(raw_date) if raw_date else EPOCH
                if origin.tzinfo is None:
                    origin = EPOCH
            fps = min(cfg.process_fps, float(stream.average_rate or cfg.process_fps))
            info: dict[str, float] = {}
            folder = out / path.stem
            video = annotated_path(folder, path)
            exporter = nullcontext() if json_only else export_video(
                video, container, stream, fps, cfg.peak.max_gap_s, cfg.pose_weights.stem
            )
            with exporter as export:
                events = file_samples(container, stream, fps, info, export=export)
                files = self.consume(events, folder, origin, window_s, info, fps, export=export, source_name=path.name)
            if not json_only:
                print(video, flush=True)
            return files

    def consume(
        self, events, folder, origin, window_s, info, fps, live=False, *,
        export: AnnotatedVideo | None = None, source_name: str | None = None,
    ):
        cfg = self.cfg
        database_url = configured_url()
        window = Window(cfg, 0.0)
        files: list[Path] = []
        next_end = window_s if window_s else float("inf")
        last_image_t = None
        started = perf_counter()

        def flush(end):
            doc = window.build(end, origin, self.models, fps)
            start = origin + timedelta(seconds=window.start)
            suffix = start.strftime("%Y%m%dT%H%M%S") + (
                f".{start.microsecond:06d}" if start.microsecond else ""
            )
            path = folder / f"{cfg.room_id}_{suffix}.json"
            write_atomic(doc, path)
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
                for identity, detection in visible.items():

                    def predict(image=image, detection=detection):
                        return self.predict_clothing(image, detection)

                    window.observe(event.time, identity, predict)
                luma = cv2.cvtColor(
                    cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
                ).mean()
                provisional = {
                    tr.id: tr.pose
                    for tr in self.counter.active.values()
                    if tr.last == event.time and tr.last - tr.since < cfg.count.min_track_age_s - EPS
                }
                if export is not None:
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
                    export.observe(event.time, overlays)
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
