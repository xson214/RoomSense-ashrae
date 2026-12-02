from copy import deepcopy

from test_output import make_doc

from roomsense.output import summarize
from roomsense.thermal import aggregate_profiles, estimate_people


def test_snapshot_uses_each_person_and_exposes_substituted_clothing():
    document = make_doc()
    other = deepcopy(document["people"][0])
    other["person_id"] = 2
    other["pose"]["label"] = "sitting"
    other["clothing"]["upper"]["label"] = "long_sleeve"
    other["clothing"]["footwear"] = {"label": "not_visible", "confidence": None}
    document["people"].append(other)
    document["summary"] = summarize(document["people"])
    document["occupancy"]["peak_count"] = 2

    profiles = estimate_people(document)

    assert profiles[0]["assumed"] == {}
    assert profiles[1]["clothing"]["footwear"] == "not_visible"
    assert profiles[1]["assumed"] == {"footwear": "shoes"}
    assert aggregate_profiles(profiles) == {"met": 1.1, "clo": 0.6}
