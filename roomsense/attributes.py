from collections import Counter
from math import ceil, floor

import numpy as np

from .types import CLASSES

PROMPTS = {
    "upper": (
        "a person in a short sleeved shirt",
        "a person wearing long sleeves",
        "a person in a sleeveless tank top",
    ),
    "lower": (
        "a person wearing long trousers or jeans",
        "a person wearing shorts",
        "a person wearing a skirt or dress",
    ),
    "footwear": (
        "feet wearing closed shoes or boots",
        "feet wearing sandals or slippers",
        "bare feet or feet wearing only socks",
    ),
}

GARMENT_PROMPTS = {
    "upper": ("a short-sleeved top", "a long-sleeved top", "a sleeveless top"),
    "lower": ("long pants", "short pants", "a skirt or dress"),
    "footwear": ("closed-toe shoes or sneakers", "open-toe sandals or slippers", "bare feet or socks only"),
}


def bounded_crop(image, box, lo, hi, min_px):
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    left = max(0, floor(max(x1, lo[0])))
    top = max(0, floor(max(y1, lo[1])))
    right = min(w, ceil(min(x2, hi[0])))
    bottom = min(h, ceil(min(y2, hi[1])))
    if min(right - left, bottom - top) >= min_px:
        return image[top:bottom, left:right]
    return None


def foot_regions(image, det, cfg, threshold):
    p = det.points
    legs = sorted(((13, 15), (14, 16)), key=lambda leg: min(p[list(leg), 2]), reverse=True)
    for knee, ankle in legs:
        if min(p[[knee, ankle], 2]) < threshold:
            continue
        side = cfg.foot_scale * np.linalg.norm(p[knee, :2] - p[ankle, :2])
        center = p[ankle, :2] + [0, side * 0.2]
        foot = bounded_crop(image, det.box, center - side / 2, center + side / 2, cfg.min_crop_px.footwear)
        if foot is not None:
            yield foot, knee, ankle


def regions(image, det, cfg, threshold):
    p = det.points

    result = dict.fromkeys(CLASSES)
    for group, indices, anchors in (("upper", range(5, 13), [5, 6]), ("lower", range(11, 17), [13, 14])):
        points = p[list(indices)]
        xy = points[points[:, 2] >= threshold, :2]
        if len(xy) >= 2 and p[anchors, 2].max() >= threshold:
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            pad = cfg.margin * (hi - lo)
            result[group] = bounded_crop(image, det.box, lo - pad, hi + pad, getattr(cfg.min_crop_px, group))
    result["footwear"] = next((foot for foot, _, _ in foot_regions(image, det, cfg, threshold)), None)
    return result


class Votes:
    def __init__(self):
        self.weights: Counter = Counter()
        self.seen = 0
        self.n: Counter = Counter()

    def add(self, label, confidence):
        if label != "not_visible":
            self.seen += 1
            if label == "unknown":
                return
            self.n[label] += 1
            self.weights[label] += confidence

    def result(self, labels, min_conf):
        if not self.seen:
            return {"label": "not_visible", "confidence": None}
        if not self.n:
            return {"label": "unknown", "confidence": 0.0}
        label = max(labels, key=lambda name: self.weights[name])
        # Mean winning confidence, reduced by its share of all visible votes.
        confidence = self.weights[label] / max(1, self.n[label])
        total = sum(self.weights.values())
        confidence *= self.weights[label] / total if total else 0.0
        return {"label": label if confidence >= min_conf else "unknown", "confidence": round(confidence, 3)}


class Apparel:
    def __init__(self, path, device, prompts=PROMPTS):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel, PreTrainedTokenizerFast

        self.device = device
        self.model = CLIPModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(path, local_files_only=True)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(path / "tokenizer.json"), pad_token="<|endoftext|>"
        )
        words = [p for group in CLASSES for p in prompts[group]]
        tokens = tokenizer(words, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            features = self.model.get_text_features(
                input_ids=tokens.input_ids, attention_mask=tokens.attention_mask
            )
            self.text = torch.nn.functional.normalize(features.pooler_output)
            self.scale = self.model.logit_scale.exp()

    def predict(self, crops):
        import torch

        groups = [group for group in CLASSES if crops[group] is not None]
        results: dict[str, tuple[str, float | None]] = dict.fromkeys(CLASSES, ("not_visible", None))
        if groups:
            images = [crops[group][:, :, ::-1].copy() for group in groups]
            pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
            with torch.inference_mode():
                features = self.model.get_image_features(pixel_values=pixels)
                scores = torch.nn.functional.normalize(features.pooler_output) @ self.text.T * self.scale
                for row, group in enumerate(groups):
                    start = list(CLASSES).index(group) * 3
                    confidence, index = scores[row, start : start + 3].softmax(0).max(0)
                    results[group] = (CLASSES[group][int(index)], float(confidence))
        return results


class TrainedApparel:
    def __init__(self, paths, device):
        from ultralytics import YOLO

        self.device = device
        self.models = {}
        for group, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            model = YOLO(str(path))
            if model.task != "classify" or set(model.names.values()) != set(CLASSES[group]):
                raise ValueError(f"{path}: incorrect classifier labels for {group}")
            self.models[group] = model

    def predict(self, crops):
        result: dict[str, tuple[str, float | None]] = {}
        for group, image in crops.items():
            if image is None:
                result[group] = ("not_visible", None)
            else:
                model = self.models[group]
                probs = model(image, imgsz=224, device=self.device, verbose=False)[0].probs
                result[group] = (model.names[probs.top1], float(probs.top1conf))
        return result
