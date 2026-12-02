import json
import os
from copy import deepcopy
from datetime import UTC, datetime
from itertools import pairwise
from threading import Thread

import pytest
from jsonschema import ValidationError

from roomsense.config import load_config
from roomsense.output import Window, validate, write_atomic
from roomsense.pipeline import Pipeline
from roomsense.types import CLASSES, Person, Sample
from roomsense.video import Event

CFG = load_config()
ORIGIN = datetime(2024, 1, 1, tzinfo=UTC)


def make_doc():
    window = Window(CFG, 0)
    for i in range(15):
        p = Person(99, 0.0, (50.0, 60.0, 150.0, 250.0), 0.91, "standing" if i < 10 else "walking", 0.8, True)
        window.samples.append(Sample(i / 5, [p]))
        window.observe(i / 5, 99, lambda: {g: (labels[0], 0.8) for g, labels in CLASSES.items()})
    return window.build(3.0, ORIGIN, {}, 5)


def test_contract_and_window_reset():
    d = make_doc()
    validate(d, 1)
    p = d["people"][0]
    assert p["person_id"] == 1 and p["pose"]["label"] == "standing"
    assert p["pose"]["distribution"]["standing"] == pytest.approx(2 / 3, abs=1e-5)
    assert p["clothing"]["upper"] == {"label": "short_sleeve", "confidence": 0.8}
    assert d["quality"] == {"status": "ok", "warnings": [], "frames_dropped_ratio": 0.0}
    empty = Window(CFG, 3.0, [(2.8, 1)]).build(6.0, ORIGIN, {}, 5)
    assert empty["people"] == [] and empty["occupancy"]["peak_time"] is None
    assert empty["quality"]["status"] == "degraded"


@pytest.mark.parametrize(
    "keys,value",
    [
        (("schema_version",), "2.0.0"),
        (("occupancy", "peak_count"), 2),
        (("summary", "pose", "walking"), 1),
        (("window", "start"), "2024-01-01T00:00:00"),
        (("window", "duration_s"), 7),
        (("occupancy", "snapshot_time"), None),
        (("occupancy", "min_count"), 2),
        (("people", 0, "pose", "label"), "jump"),
        (("people", 0, "pose", "confidence"), 1.2),
        (("people", 0, "pose", "confidence"), float("nan")),
        (("people", 0, "pose", "distribution", "standing"), 0),
        (("people", 0, "clothing", "upper", "label"), "not_visible"),
        (("people", 0, "clothing", "upper", "confidence"), None),
        (("people", 0, "bbox_xyxy"), [2, 0, 1, 1]),
    ],
)
def test_reject_invalid(keys, value):
    doc = make_doc()
    target = doc
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises((ValueError, ValidationError)):
        validate(doc)


def test_raw_bound_duplicate_and_missing_fields():
    doc = make_doc()
    with pytest.raises(ValueError):
        validate(doc, 0)
    duplicate = deepcopy(doc["people"][0])
    doc["people"].append(duplicate)
    doc["occupancy"]["peak_count"] = 2
    from roomsense.output import summarize

    doc["summary"] = summarize(doc["people"])
    with pytest.raises(ValueError, match="duplicate"):
        validate(doc)
    del doc["camera_id"]
    with pytest.raises(ValidationError):
        validate(doc)


def test_atomic_readers(tmp_path):
    doc = make_doc()
    path = tmp_path / "window.json"
    write_atomic(doc, path)

    def write_many():
        for i in range(25):
            write_atomic({**doc, "camera_id": str(i)}, path)

    thread = Thread(target=write_many)
    thread.start()
    reads = 0
    while thread.is_alive():
        try:
            payload = path.read_text(encoding="utf-8")
        except PermissionError:
            # Windows can briefly deny a new read handle during the replacement.
            if os.name != "nt":
                raise
            continue
        assert json.loads(payload)["occupancy"]["peak_count"] == 1
        reads += 1
    thread.join()
    assert reads > 0
    assert json.loads(path.read_text(encoding="utf-8"))["camera_id"] == "24"
    assert list(tmp_path.iterdir()) == [path]


def test_three_windows_gap_and_repeat(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from roomsense.tracking import Counter

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.cfg, pipeline.models, pipeline.device = CFG, {}, "cpu"
    pipeline.counter = Counter(CFG)
    pipeline.detector = SimpleNamespace(detect=lambda frame: [], reset=lambda: None)
    image = np.full((20, 20, 3), 128, np.uint8)
    events = [Event(i / 5, image) for i in range(15)] + [Event(4.0, warning="stream_disconnected")]
    events += [Event(i / 5, image) for i in range(30, 36)]

    def run():
        paths = pipeline.consume(events, tmp_path, ORIGIN, 3, {"end": 7.2}, 5)
        return [json.loads(p.read_text()) for p in paths]

    first, second = run(), run()
    assert len(first) == 3
    assert first[1]["quality"]["status"] == "degraded" and first[1]["window"]["frames_processed"] == 0
    for a, b in pairwise(first):
        assert a["window"]["end"] == b["window"]["start"]
    for a, b in zip(first, second):
        a.pop("generated_at")
        b.pop("generated_at")
        assert a == b


def test_pk20_22_turnover_and_short_visitor():
    from test_perception import person

    from roomsense.tracking import Counter

    counter, window = Counter(CFG), Window(CFG, 0)
    for i in range(55):
        pair = [person(), person(2, 200)] if i < 25 else [person(), person(3, 500)]
        if 32 <= i < 40:
            pair.append(person(4, 700))
        views, _ = counter.update(i / 5, pair)
        window.samples.append(Sample(i / 5, views))
    out = window.build(11.0, ORIGIN, {}, 5)
    assert len(out["people"]) == out["occupancy"]["peak_count"] == 2
