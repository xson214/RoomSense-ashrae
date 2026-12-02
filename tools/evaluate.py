"""Compare a predicted window with ground truth annotated at its snapshot frame."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from roomsense.output import validate
from roomsense.types import CLASSES, iou


def match_boxes(pred, truth, threshold=0.5):
    if not pred or not truth:
        return []
    overlap = np.array([[iou(a, b) for b in truth] for a in pred])
    # Maximize the number of valid pairs first, then their total IoU.
    score = (overlap >= threshold) * (1 + min(overlap.shape) + overlap)
    rows, cols = linear_sum_assignment(-score)
    return [(i, j) for i, j in zip(rows.tolist(), cols.tolist()) if overlap[i, j] >= threshold]


def compare(pred, truth):
    validate(pred)
    frames = truth.get("frames", [])
    validate({k: v for k, v in truth.items() if k != "frames"})
    if any(pred[key] != truth[key] for key in ("room_id", "camera_id")) or any(
        datetime.fromisoformat(pred["window"][key]) != datetime.fromisoformat(truth["window"][key])
        for key in ("start", "end")
    ):
        raise ValueError("pred and gt must describe the same camera and window")
    po, gt = pred["occupancy"], truth["occupancy"]
    metrics = {"peak_error": po["peak_count"] - gt["peak_count"], "peak_time_within_2s": None}
    if po["peak_time"] and gt["peak_time"]:
        offset = (
            datetime.fromisoformat(po["peak_time"]) - datetime.fromisoformat(gt["peak_time"])
        ).total_seconds()
        metrics["peak_time_within_2s"] = -2 <= offset <= gt["peak_hold_s"] + 2
    preds, targets = pred["people"], truth["people"]
    if (
        preds
        and targets
        and datetime.fromisoformat(po["snapshot_time"]) != datetime.fromisoformat(gt["snapshot_time"])
    ):
        snap = datetime.fromisoformat(po["snapshot_time"])
        annotations = [f["people"] for f in frames if datetime.fromisoformat(f["time"]) == snap]
        if len(annotations) != 1:
            metrics["attribute_comparison"] = "requires_ground_truth_at_prediction_snapshot"
            return metrics
        targets = annotations[0]
    pairs = match_boxes([p["bbox_xyxy"] for p in preds], [p["bbox_xyxy"] for p in targets])
    metrics.update(
        matched=len(pairs), unmatched_predictions=len(preds) - len(pairs), missed=len(targets) - len(pairs)
    )
    confusion = {}
    for group in ("pose", *CLASSES):
        values: Counter = Counter()
        for i, j in pairs:
            a, b = preds[i], targets[j]
            if group != "pose":
                a, b = a["clothing"], b["clothing"]
            values[(b[group]["label"], a[group]["label"])] += 1
        confusion[group] = [{"truth": a, "predicted": b, "n": n} for (a, b), n in sorted(values.items())]
    metrics["confusion"] = confusion
    return metrics


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pred", type=Path)
    cli.add_argument("gt", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.pred, args.gt))), indent=2
        )
    )
