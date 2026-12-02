from dataclasses import dataclass, field

import numpy as np

EPS = 1e-8
POSES = ("lying", "sitting", "standing", "walking", "unknown")
CLASSES = {
    "upper": ("short_sleeve", "long_sleeve", "sleeveless"),
    "lower": ("long_pants", "shorts", "skirt_dress"),
    "footwear": ("shoes", "sandals_slippers", "barefoot_socks"),
}
Box = tuple[float, float, float, float]


@dataclass
class Detection:
    id: int
    box: Box
    confidence: float
    points: np.ndarray


@dataclass(frozen=True)
class Person:
    id: int
    since: float
    box: Box
    confidence: float
    pose: str
    pose_conf: float
    visible: bool


@dataclass
class Sample:
    time: float
    people: list[Person]
    dark: bool = False
    provisional_poses: dict[int, str] = field(default_factory=dict)


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0
