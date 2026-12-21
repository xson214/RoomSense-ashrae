"""Read garment coverage along the tracked person's limbs in an ATR parsing map."""

import cv2
import numpy as np

from .attributes import foot_regions
from .types import CLASSES

HIDDEN = ("not_visible", None)
UNCERTAIN = ("unknown", 0.0)


def choose(scores):
    if not scores:
        return UNCERTAIN
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    label, score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    if score < 0.56 or score - runner_up < 0.10:
        return UNCERTAIN
    return label, float(score)


class GarmentMap:
    def __init__(self, probabilities, points, bounds, threshold):
        self.prob = cv2.blur(probabilities, (3, 3))
        self.points = points
        self.origin = np.array(bounds[:2])
        self.size = np.array(bounds[2:]) - self.origin
        self.threshold = threshold

    def sample(self, a, b, start, end):
        first, second = self.points[[a, b]]
        if min(first[2], second[2]) < self.threshold:
            return None
        direction = second[:2] - first[:2]
        if np.linalg.norm(direction) < 4:
            return None
        xy = first[:2] + np.linspace(start, end, 7)[:, None] * direction
        xy = (xy - self.origin) / self.size
        inside = xy[(xy >= 0).all(axis=1) & (xy < 1).all(axis=1)]
        if len(inside) < 5:
            return None
        h, w = self.prob.shape[:2]
        col, row = (inside * [w, h]).astype(int).T
        return self.prob[row, col].mean(axis=0)

    def upper_crop(self, rgb):
        """Find the upper garment at the detected shoulders and keep context around its cuffs."""
        mask = (self.prob[:, :, [4, 7, 14, 15]].sum(axis=2) > 0.48).astype(np.uint8)
        _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        h, w = mask.shape
        joints = self.points[5:9]
        xy = (joints[joints[:, 2] >= self.threshold, :2] - self.origin) / self.size
        inside = xy[(xy >= 0).all(axis=1) & (xy < 1).all(axis=1)]
        if not len(inside):
            return None
        col, row = (inside * [w, h]).astype(int).T
        labels = components[row, col]
        labels = labels[labels != 0]
        if not len(labels):
            return None
        label = np.bincount(labels).argmax()
        if stats[label, cv2.CC_STAT_AREA] < 0.04 * w * h:
            return None
        mask = cv2.resize((components == label).astype(np.uint8), rgb.shape[1::-1],
                          interpolation=cv2.INTER_NEAREST)
        _, y, cw, ch = cv2.boundingRect(mask)
        if min(cw, ch) < 16:
            return None
        # Keep cuffs and their surroundings: erasing the skin beside a cuff removes
        # the sleeve-length cue. Trim the legs of full-length detections.
        return rgb[:min(rgb.shape[0], y + ch + max(2, ch // 8)), :, ::-1].copy()

    def sleeves(self):
        scores: dict[str, float] = {}
        visible = False
        for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
            upper = self.sample(shoulder, elbow, 0.18, 0.48)
            fore = self.sample(elbow, wrist, 0.12, 0.73)
            if upper is None or fore is None:
                continue
            fabric = upper[4] + upper[7]
            skin = upper[14] + upper[15]
            fore_fabric = fore[4] + fore[7]
            fore_skin = fore[14] + fore[15]
            visible |= min(fabric + skin, fore_fabric + fore_skin) > 0.45
            evidence = {
                "long_sleeve": min(fabric, fore_fabric),
                "short_sleeve": min(fabric, fore_skin),
                "sleeveless": min(skin, fore_skin),
            }
            for label, score in evidence.items():
                scores[label] = max(scores.get(label, 0), score)
        return choose(scores) if visible else HIDDEN

    def lower(self):
        scores: dict[str, float] = {}
        visible = False
        for hip, knee, ankle in ((11, 13, 15), (12, 14, 16)):
            thigh = self.sample(hip, knee, 0.12, 0.6)
            if thigh is None:
                continue
            skirt = thigh[5] + thigh[7]
            pants = thigh[6]
            visible |= skirt + pants > 0.45
            scores["skirt_dress"] = max(scores.get("skirt_dress", 0), skirt)
            shin = self.sample(knee, ankle, 0.05, 0.42)
            if shin is not None:
                scores["long_pants"] = max(scores.get("long_pants", 0), min(pants, shin[6]))
                scores["shorts"] = max(scores.get("shorts", 0), min(pants, shin[12] + shin[13]))
        return choose(scores) if visible else HIDDEN


class ParsedApparel:
    def __init__(self, path, device, classifier):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.model = SegformerForSemanticSegmentation.from_pretrained(path, local_files_only=True)
        self.model.to(device).eval()
        self.dtype = torch.float32
        self.batch_size = 4
        if torch.device(device).type == "cuda":
            self.model.half()
            self.dtype = torch.float16
            total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
            self.batch_size = 4 if total_gb <= 6.0 else 8
        self.processor = SegformerImageProcessor.from_pretrained(path, local_files_only=True)
        self.device = device
        self.classifier = classifier
        self.torch = torch

    def predict_person(self, image, detection, threshold, cfg):
        return self.predict_batch(image, [detection], threshold, cfg)[0]

    def predict_batch(self, image, detections, threshold, cfg, batch_size=None):
        if not detections:
            return []
        chunk_size = self.batch_size if batch_size is None else batch_size
        h, w = image.shape[:2]
        results: list[dict[str, tuple[str, float | None]]] = [
            dict.fromkeys(CLASSES, HIDDEN) for _ in detections
        ]
        valid = []
        for idx, detection in enumerate(detections):
            x1, y1, x2, y2 = detection.box
            left, top = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
            right, bottom = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
            if min(right - left, bottom - top) < 16:
                continue
            rgb = image[top:bottom, left:right, ::-1].copy()
            valid.append((idx, detection, (left, top, right, bottom), rgb))
        if not valid:
            return results

        parsed_entries = []
        crops_list = []
        for start in range(0, len(valid), chunk_size):
            chunk = valid[start : start + chunk_size]
            inputs = self.processor(images=[item[3] for item in chunk], return_tensors="pt")
            with self.torch.inference_mode():
                pixels = inputs.pixel_values.to(self.device, dtype=self.dtype)
                logits = self.model(pixels).logits.float()
                probs = logits.softmax(1).permute(0, 2, 3, 1).contiguous().cpu().numpy()
            for (idx, detection, bounds, rgb), prob in zip(chunk, probs):
                parsed = GarmentMap(prob, detection.points, bounds, threshold)
                crops = {"upper": parsed.upper_crop(rgb), "lower": None, "footwear": None}
                best_support, shoe_support = 0.0, 0.0
                for foot_crop, knee, ankle in foot_regions(image, detection, cfg, threshold):
                    # A desk edge or the bottom of a clipped box can also yield a plausible ankle.
                    end = parsed.sample(knee, ankle, 0.97, 1.13)
                    if end is None:
                        continue
                    shoe, leg = end[9] + end[10], end[12] + end[13]
                    support = max(shoe, leg)
                    if support >= 0.55 and support > best_support:
                        crops["footwear"] = foot_crop
                        best_support, shoe_support = support, shoe
                parsed_entries.append((idx, parsed, shoe_support))
                crops_list.append(crops)

        if hasattr(self.classifier, "predict_batch"):
            appearances = self.classifier.predict_batch(crops_list)
        else:
            appearances = [self.classifier.predict(crops) for crops in crops_list]

        for (idx, parsed, shoe_support), appearance in zip(parsed_entries, appearances):
            feet = appearance["footwear"]
            if feet[0] == "barefoot_socks" and shoe_support >= 0.65:
                feet = UNCERTAIN
            results[idx] = {
                "upper": sleeve_consensus(parsed.sleeves(), appearance["upper"]),
                "lower": parsed.lower(),
                "footwear": feet,
            }
        return results


def sleeve_consensus(coverage, appearance):
    label, score = coverage
    other, confidence = appearance
    if confidence is None:
        return coverage
    if score is None or label == "unknown":
        return appearance if confidence >= 0.62 else UNCERTAIN
    if label == other:
        return label, (score + confidence) / 2
    if score >= 0.83 and confidence < 0.72:
        return coverage
    if confidence >= 0.83 and score < 0.72:
        return appearance
    return UNCERTAIN
