from collections import Counter, deque
from math import atan2, degrees

import numpy as np

from .config import Pose
from .types import EPS, Detection


def angle(a, b, c):
    u, v = a - b, c - b
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length < EPS:
        return None
    return degrees(np.arccos(np.clip(np.dot(u, v) / length, -1.0, 1.0)))


def geometry(d: Detection, threshold):
    p = d.points
    sides = [(s, h) for s, h in ((5, 11), (6, 12)) if min(p[[s, h], 2]) >= threshold]
    if not sides:
        return None
    shoulder = p[[s for s, _ in sides], :2].mean(axis=0)
    hip = p[[h for _, h in sides], :2].mean(axis=0)
    dx, dy = shoulder - hip
    length = np.linalg.norm(shoulder - hip)
    if length < EPS:
        return None
    legs = [(h, h + 2, h + 4) for h in (11, 12) if p[h, 2] >= threshold]
    side = max(legs, key=lambda ids: (min(p[list(ids), 2]) >= threshold, p[ids[1], 2]))
    h, k, a = p[list(side)]
    thigh = abs(k[1] - h[1]) / length if k[2] >= threshold else None
    knee = angle(h[:2], k[:2], a[:2]) if min(k[2], a[2]) >= threshold else None
    return hip, length, degrees(atan2(abs(dx), abs(dy))), thigh, knee


def classify(ar, features, walking, cfg: Pose):
    if features is None:
        return ("lying", 0.35) if ar > cfg.weak_lying_ar else ("unknown", 0.0)
    _, _, tilt, thigh, knee = features
    if tilt > cfg.lying_angle or (ar > cfg.lying_ar and tilt > cfg.tilted_angle):
        return "lying", 0.85
    if (knee is not None and knee < cfg.sitting_knee) or (thigh is not None and thigh < cfg.sitting_thigh):
        return "sitting", 0.8
    if knee is None:
        return "unknown", 0.0
    return ("walking" if walking else "standing"), 0.8


class PoseHistory:
    def __init__(self):
        self.hips: deque = deque()
        self.votes: deque = deque()
        self.fast_since: float | None = None
        self.label: str | None = None
        self.raw: str | None = None
        self.raw_since = 0.0
        self.visual_time = float("-inf")
        self.visual: tuple[str, float] | None = None

    def update(self, t, d, cfg, threshold):
        features = geometry(d, threshold)
        while self.hips and t - self.hips[0][0] > cfg.speed_window_s + EPS:
            self.hips.popleft()
        speed = 0.0
        if features is not None:
            hip, length = features[:2]
            if self.hips:
                first, origin = self.hips[0]
                speed = np.linalg.norm(hip - origin) / (length * max(EPS, t - first))
            self.hips.append((t, hip))
        else:
            self.hips.clear()
        if speed <= cfg.speed_threshold:
            self.fast_since = None
        elif self.fast_since is None:
            self.fast_since = t
        walking = self.fast_since is not None and t - self.fast_since >= cfg.walking_hold_s - EPS
        x1, y1, x2, y2 = d.box
        raw, conf = classify((x2 - x1) / max(EPS, y2 - y1), features, walking, cfg)
        if cfg.visual_weights:
            if raw == "lying" and (features is None or features[3] is None):
                # A wide upper-body box or a student leaning over a desk can look horizontal.
                raw, conf = "unknown", 0.0
            if t - self.visual_time <= cfg.visual_interval_s + EPS and self.visual is not None:
                raw, conf = combine_posture(raw, conf, self.visual, walking, self.label)
        if self.raw != raw:
            self.raw, self.raw_since = raw, t
        self.votes.append((t, raw, conf))
        while t - self.votes[0][0] >= cfg.smooth_s:
            self.votes.popleft()
        counts = Counter(v[1] for v in self.votes)
        if self.label is None or (
            counts[raw] == max(counts.values()) and t - self.raw_since >= cfg.change_s - EPS
        ):
            self.label = raw
        confidence = sum(v[2] for v in self.votes if v[1] == self.label) / len(self.votes)
        return self.label, confidence


def combine_posture(raw, confidence, visual, walking, previous=None):
    label, score = visual
    if label == "unknown":
        return raw, confidence
    if label == raw:
        return raw, (confidence + score) / 2
    if raw == "walking" and label == "standing":
        return raw, confidence
    if label == "lying" and score < 0.85:
        return raw, confidence
    # A fresh image in agreement with an established posture can sustain it through
    # partial occlusion. Missing evidence and a different posture still use the normal gates.
    threshold = 0.50 if label == previous and label in ("sitting", "standing") else 0.60
    if (raw == "unknown" and score >= threshold) or (raw != "walking" and score >= 0.83):
        return ("walking" if label == "standing" and walking else label), score
    return raw, confidence
