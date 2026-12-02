from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from roomsense.attributes import Votes, regions
from roomsense.config import Config, load_config
from roomsense.garments import GarmentMap, sleeve_consensus
from roomsense.pose import PoseHistory, angle, classify, combine_posture, geometry
from roomsense.posture_image import posture_crop
from roomsense.tracking import Counter, distinct_pose_indices
from roomsense.types import Detection

CFG = load_config()


def person(i=1, x=0):
    p = np.array([[80.0, 20.0, 0.9]] * 17)
    for a, b, y in [(5, 6, 60), (7, 8, 100), (9, 10, 140), (11, 12, 150), (13, 14, 220), (15, 16, 290)]:
        p[[a, b], 0] = [55, 115]
        p[[a, b], 1] = y
    p[:, 0] += x
    return Detection(i, (x + 20, 8.0, x + 155, 335.0), 0.95, p)


@pytest.mark.parametrize("point,expected", [([1, 0], 0), ([0, 1], 90), ([-1, 0], 180)])
def test_angles(point, expected):
    assert angle(np.array([1, 0]), np.zeros(2), np.array(point)) == pytest.approx(expected)


def test_pose_rules():
    d = person()

    def label():
        return classify(0.5, geometry(d, 0.5), False, CFG.pose)[0]

    assert label() == "standing"
    d.points[13:15, 1] = 150
    d.points[13:17, 0] += 60
    assert label() == "sitting"
    d.points[:, :2] = d.points[:, [1, 0]]
    assert label() == "lying"
    d.points[11:13] = d.points[5:7]
    assert geometry(d, 0.5) is None and label() == "unknown"
    d = person()
    d.points[13:, 2] = 0.1
    assert label() == "unknown"
    d.points[5:7, 2] = 0.1
    assert label() == "unknown"
    assert classify(1.41, None, False, CFG.pose)[0] == "lying"


@pytest.mark.parametrize("scale,mirror", [(0.5, 1), (2, 1), (1, -1)])
def test_invariance_walking_and_smoothing(scale, mirror):
    history = PoseHistory()
    labels = []
    for i in range(25):
        d = person(x=max(0, i - 6) * 16)
        if i == 3:
            d.points[13:15, 1] = 150
        d.points[:, :2] *= [scale * mirror, scale]
        labels.append(history.update(i / 5, d, CFG.pose, 0.5)[0])
    assert set(labels[:7]) == {"standing"} and labels[-1] == "walking"


def test_regions_and_visibility():
    im = np.zeros((345, 180, 3), np.uint8)
    d = person()
    assert all(v is not None for v in regions(im, d, CFG.attributes, 0.5).values())
    d.points[15:17, 2] = 0.1
    assert regions(im, d, CFG.attributes, 0.5)["footwear"] is None
    assert all(v is None for v in regions(im[:30, :30], d, CFG.attributes, 0.5).values())
    im[:] = [7, 11, 15]
    near_edge = regions(im, person(x=-40), CFG.attributes, 0.5)
    assert np.all(near_edge["upper"][0, 0] == [7, 11, 15])


@pytest.mark.parametrize("cuff,label", [(0, "sleeveless"), (23, "short_sleeve"), (48, "long_sleeve")])
def test_small_visible_sleeves(cuff, label):
    # The original 32-pixel crop is narrower than the old 48-pixel gate.
    probs = np.zeros((48, 32, 18), np.float32)
    probs[:cuff, :, 4] = 1
    probs[cuff:, :, 14] = 1
    points = np.zeros((17, 3))
    points[[5, 7, 9]] = [[14, 4, .9], [14, 22, .9], [16, 42, .9]]
    garment = GarmentMap(probs, points, (0, 0, 32, 48), .5)
    assert garment.sleeves()[0] == label
    assert garment.lower() == ("not_visible", None)


def test_conflicting_sleeve_evidence_can_abstain():
    result = sleeve_consensus(("short_sleeve", 0.91), ("long_sleeve", 0.94))
    assert result[0] == "unknown"
    votes = Votes()
    votes.add(*result)
    assert votes.result(("short_sleeve", "long_sleeve", "sleeveless"), 0)["label"] == "unknown"


def test_votes():
    v = Votes()
    labels = ("a", "b")
    assert v.result(labels, 0.5) == {"label": "not_visible", "confidence": None}
    for _ in range(9):
        v.add("not_visible", None)
    v.add("a", 0.4)
    assert v.result(labels, 0.5)["label"] == "unknown"
    v = Votes()
    for label, conf in [("a", 0.6)] * 3 + [("b", 0.95)] * 2:
        v.add(label, conf)
    assert v.result(labels, 0.0)["label"] == "b"
    v = Votes()
    for label in reversed(labels):
        v.add(label, 0.9)
    assert v.result(labels, 0.0)["label"] == "a"


def test_counter_age_grace_handover():
    counter = Counter(CFG)
    for i in range(5):
        assert not counter.update(i / 5, [person()])[0]
    initial = counter.update(1.0, [person()])[0][0]
    assert counter.update(1.6, [])[0][0].id == initial.id
    swapped = counter.update(1.8, [person(99)])[0]
    assert len(swapped) == 1 and swapped[0].id == initial.id
    assert not counter.update(3.0, [])[0]


def test_counter_exclusions_and_missing_points():
    cfg = CFG.model_copy(update={"exclusion_zones": [[(0, 0), (200, 0), (200, 400), (0, 400)]]})
    counter = Counter(cfg)
    assert not counter.accepts(person())
    d = person(x=300)
    assert counter.accepts(d)
    d.points[3:, 2] = 0
    assert not counter.accepts(d)
    assert not counter.accepts(replace(person(), box=(0, 0, 0, 0)))


def test_bad_config():
    value = CFG.model_dump()
    value["peak"]["min_hold_s"] = -1
    with pytest.raises(ValidationError):
        Config.model_validate(value)
    value.pop("room_id")
    with pytest.raises(ValidationError):
        Config.model_validate(value)


def test_can_read_posture_from_one_side_and_abstain_on_a_face():
    d = person()
    d.points[[5, 11, 13, 15], 2] = 0
    assert classify(.5, geometry(d, .5), False, CFG.pose)[0] == "standing"
    d.points[5:, 2] = 0
    assert posture_crop(np.zeros((340, 180, 3), np.uint8), d, .5) is None
    assert combine_posture("unknown", 0, ("sitting", .4), False)[0] == "unknown"
    assert combine_posture("unknown", 0, ("sitting", .54), False)[0] == "unknown"
    assert combine_posture("unknown", 0, ("sitting", .54), False, "sitting")[0] == "sitting"
    assert combine_posture("unknown", 0, ("standing", .54), False, "sitting")[0] == "unknown"
    assert combine_posture("walking", .8, ("standing", .99), True)[0] == "walking"


def test_posture_of_occluded_tracks_uses_each_persons_current_image():
    class Visual:
        def predict(self, image, detections, threshold):
            assert image is not None
            return {d.id: ("sitting" if d.id == 1 else "standing", .95) for d in detections}

    counter = Counter(CFG, Visual())
    detections = [person(1), person(2, 200)]
    for d in detections:
        d.points[11:, 2] = 0
    image = np.zeros((345, 400, 3), np.uint8)
    for i in range(7):
        people, _ = counter.update(i / 5, detections, image)
    assert [p.pose for p in people] == ["sitting", "standing"]
    for i in range(7, 16):
        people, _ = counter.update(i / 5, detections)
    assert all(p.pose == "unknown" for p in people)


def test_pose_dedup_retains_a_distinct_person_with_an_overlapping_box():
    boxes = np.array([(20, 20, 70, 70), (18, 20, 72, 115), (22, 21, 75, 72)])
    scores = np.array([0.5, 0.8, 0.7])
    points = np.zeros((3, 17, 3))
    points[0, :5] = [(35 + i * 2, 36, 0.9) for i in range(5)]
    points[1, :5] = points[0, :5] + [1, 0, 0]
    points[2, :5] = points[0, :5] + [18, 3, 0]
    assert distinct_pose_indices(boxes, scores, points, 0.5) == [1, 2]

