import json
import os
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

from jsonschema import Draft202012Validator

from .attributes import Votes
from .peak import find_peak
from .types import CLASSES, EPS, POSES

SCHEMA = json.loads(Path(__file__).with_name("output.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)


def summarize(people):
    result = {"pose": dict.fromkeys(POSES, 0)}
    result.update(
        {group: dict.fromkeys((*labels, "unknown", "not_visible"), 0) for group, labels in CLASSES.items()}
    )
    for person in people:
        result["pose"][person["pose"]["label"]] += 1
        for group in CLASSES:
            result[group][person["clothing"][group]["label"]] += 1
    return result


def validate(doc, raw_max=None):
    VALIDATOR.validate(doc)
    json.dumps(doc, allow_nan=False)
    occ, people, window = doc["occupancy"], doc["people"], doc["window"]
    n = occ["peak_count"]
    if n != len(people) or doc["summary"] != summarize(people):
        raise ValueError("occupancy, summary and people disagree")
    if n != len({p["person_id"] for p in people}):
        raise ValueError("duplicate person_id")
    start, end = (datetime.fromisoformat(window[key]) for key in ("start", "end"))
    datetime.fromisoformat(doc["generated_at"])
    if end <= start or abs((end - start).total_seconds() - window["duration_s"]) > 0.002:
        raise ValueError("invalid window duration")
    if n:
        if not (occ["peak_time"] and occ["snapshot_time"]):
            raise ValueError("missing peak or snapshot time")
        peak, snap = (datetime.fromisoformat(occ[key]) for key in ("peak_time", "snapshot_time"))
        if not start <= peak <= snap < end:
            raise ValueError("peak or snapshot outside window")
    elif occ["peak_time"] is not None or occ["snapshot_time"] is not None or occ["peak_hold_s"] != 0:
        raise ValueError("nonempty peak interval for empty peak")
    if occ["min_count"] > occ["mean_count"] or (raw_max is not None and n > raw_max):
        raise ValueError("invalid count bounds")
    for p in people:
        if abs(sum(p["pose"]["distribution"].values()) - 1) > 0.01:
            raise ValueError("invalid pose distribution")
        x1, y1, x2, y2 = p["bbox_xyxy"]
        if x1 >= x2 or y1 >= y2:
            raise ValueError("invalid bbox")


def write_atomic(doc, path):
    validate(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp", dir=path.parent, delete=False
        ) as f:
            tmp = Path(f.name)
            json.dump(doc, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        deadline = monotonic() + 2.0
        while True:
            try:
                os.replace(tmp, path)
                break
            except PermissionError as exc:
                # A Windows reader may have opened the old file without delete sharing.
                if getattr(exc, "winerror", None) not in (5, 32) or monotonic() >= deadline:
                    raise
                sleep(0.01)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


class Window:
    def __init__(self, cfg, start, context=()):
        self.cfg, self.start = cfg, start
        self.context = list(context)  # only (timestamp, count) from earlier windows
        self.samples = []
        self.votes: dict = defaultdict(lambda: {group: Votes() for group in CLASSES})
        self.last_vote: dict = {}
        self.track_calls: Counter = Counter()
        self.warnings: set[str] = set()
        self.last_snapshot_t: float | None = None

    def needs_clothing(self, track_id, t, max_votes: int | None = None) -> bool:
        if t - self.last_vote.get(track_id, float("-inf")) < self.cfg.attributes.every_s - EPS:
            return False
        limit = self.cfg.attributes.max_votes if max_votes is None else max_votes
        if limit is None:
            return True
        calls = self.track_calls[track_id]
        if calls < limit:
            return True
        if calls >= limit + 2:
            return False
        track_votes = self.votes[track_id]
        seen_groups = [group for group in CLASSES if track_votes[group].seen > 0]
        if not seen_groups:
            return True
        return not all(
            track_votes[group].settled(CLASSES[group], self.cfg.attributes.min_conf, limit)
            for group in seen_groups
        )

    def record_clothing(self, t, track_id, prediction):
        for group, (label, conf) in prediction.items():
            self.votes[track_id][group].add(label, conf)
        self.last_vote[track_id] = t
        self.track_calls[track_id] += 1

    def observe(self, t, track_id, predict, max_votes: int | None = None):
        if self.needs_clothing(track_id, t, max_votes=max_votes):
            self.record_clothing(t, track_id, predict())

    def clothing(self, track_id):
        return {
            group: self.votes[track_id][group].result(labels, self.cfg.attributes.min_conf)
            for group, labels in CLASSES.items()
        }

    def counts(self):
        return self.context + [(s.time, len(s.people)) for s in self.samples]

    def tail(self, end):
        horizon = self.cfg.peak.min_hold_s + self.cfg.peak.median_window_s / 2
        return [(t, c) for t, c in self.counts() if t >= end - horizon - EPS]

    def build(self, end, origin, models, effective_fps):
        cfg, samples = self.cfg, self.samples
        ts = [t for t, _ in self.counts()]
        counts = [c for _, c in self.counts()]
        peak = find_peak(ts, counts, self.start, cfg.peak, end)
        warnings = self.warnings.union(peak.warnings)
        duration = end - self.start

        def stamp(t):
            return (origin + timedelta(seconds=t)).isoformat(timespec="microseconds")

        people, snapshot_time = [], None
        distribution: dict = defaultdict(Counter)
        for index, s in enumerate(samples):
            next_t = samples[index + 1].time if index + 1 < len(samples) else end
            dt = next_t - s.time
            if dt > cfg.peak.max_gap_s:
                dt = min(dt, 1 / effective_fps)
            for p in s.people:
                distribution[p.id][p.pose if p.visible else "unknown"] += dt
            for identity, label in s.provisional_poses.items():
                distribution[identity][label] += dt
        self.last_snapshot_t = None
        if peak.snapshot is not None:
            snap = samples[peak.snapshot - len(self.context)]
            self.last_snapshot_t = snap.time
            snapshot_time = stamp(snap.time)
            chosen = sorted(snap.people, key=lambda p: (p.since, p.id))[: peak.count]
            for number, p in enumerate(chosen, 1):
                dist = distribution[p.id]
                total = sum(dist.values())
                if not p.visible:
                    warnings.add("lost_track_at_snapshot")
                people.append(
                    {
                        "person_id": number,
                        "bbox_xyxy": [round(x, 3) for x in p.box],
                        "detection_confidence": round(p.confidence, 3),
                        "pose": {
                            "label": p.pose if p.visible else "unknown",
                            "confidence": round(p.pose_conf, 3) if p.visible else 0.0,
                            "distribution": {label: round(dist[label] / total, 5) for label in POSES},
                        },
                        "clothing": self.clothing(p.id),
                    }
                )
        raw = counts[len(self.context) :]
        expected = max(1, ceil_samples(end, effective_fps) - ceil_samples(self.start, effective_fps))
        dropped = max(0.0, 1 - len(raw) / expected)
        if dropped > cfg.quality.dropped_fraction:
            warnings.add("missing_frames")
        if samples and sum(s.dark for s in samples) / len(samples) >= cfg.quality.dark_fraction:
            warnings.add("low_light")
        doc = {
            "schema_version": "1.0.0",
            "generated_at": datetime.now(UTC).isoformat(),
            "room_id": cfg.room_id,
            "camera_id": cfg.camera_id,
            "window": {
                "start": stamp(self.start),
                "end": stamp(end),
                "duration_s": duration,
                "frames_processed": len(raw),
                "fps_processed": round(len(raw) / duration, 3),
            },
            "occupancy": {
                "peak_count": peak.count,
                "peak_time": stamp(peak.start) if peak.start is not None else None,
                "peak_hold_s": round(peak.hold, 3),
                "snapshot_time": snapshot_time,
                "mean_count": round(sum(raw) / len(raw), 3) if raw else 0.0,
                "min_count": min(raw, default=0),
                "method": "max_stable_count",
                "params": {**cfg.peak.model_dump(), "min_track_age_s": cfg.count.min_track_age_s},
            },
            "people": people,
            "summary": summarize(people),
            "quality": {
                "status": "degraded" if warnings else "ok",
                "warnings": sorted(warnings),
                "frames_dropped_ratio": round(dropped, 4),
            },
            "models": models,
        }
        validate(doc, max(raw, default=0))
        return doc


def ceil_samples(t, fps):
    from math import ceil

    return ceil(t * fps - EPS)
