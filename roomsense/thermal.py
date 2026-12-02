"""Translate a RoomSense snapshot into the two personal inputs of the PMV model."""

from statistics import mean

from .output import validate

# Representative indoor activities from ASHRAE Handbook, Thermal Comfort.
MET = {"lying": 0.8, "sitting": 1.0, "standing": 1.2, "walking": 1.7}
DEFAULT_MET = 1.2
# Demo estimates inspired by the ASHRAE garment and ensemble tables. RoomSense
# cannot see fabric thickness or distinguish a jacket from a long-sleeved shirt.
CLO = {
    "upper": {"sleeveless": 0.12, "short_sleeve": 0.19, "long_sleeve": 0.25},
    "lower": {"shorts": 0.08, "long_pants": 0.22, "skirt_dress": 0.14},
    "footwear": {"shoes": 0.06, "sandals_slippers": 0.02, "barefoot_socks": 0.01},
}
DEFAULT_CLO = {"upper": "short_sleeve", "lower": "long_pants", "footwear": "shoes"}
BASE_CLO = 0.10


def estimate_people(document):
    validate(document)
    profiles = []
    for person in document["people"]:
        pose = person["pose"]["label"]
        clothing = {group: person["clothing"][group]["label"] for group in CLO}
        assumed: dict[str, str | float] = {}
        if pose not in MET:
            assumed["met"] = DEFAULT_MET
        clo = BASE_CLO
        for group, labels in CLO.items():
            label = clothing[group]
            if label not in labels:
                label = DEFAULT_CLO[group]
                assumed[group] = label
            clo += labels[label]
        profiles.append({
            "person_id": person["person_id"],
            "pose": pose,
            "clothing": clothing,
            "met": MET.get(pose, DEFAULT_MET),
            "clo": round(clo, 3),
            "assumed": assumed,
        })
    return profiles


def aggregate_profiles(profiles):
    """Give each confirmed person at the snapshot equal weight."""
    return {key: round(mean(profile[key] for profile in profiles), 3) for key in ("met", "clo")}
