"""Visual posture evidence for a tracked person whose joints may be occluded."""

from math import ceil, floor

import cv2
import numpy as np

POSTURE_TEXT = {
    "sitting": (
        "a person sitting on a chair.",
        "a person seated at a desk.",
        "a seated person leaning forward in their seat.",
    ),
    "standing": (
        "a person standing on their feet.",
        "a person standing beside a desk.",
        "a standing person leaning forward.",
    ),
    "lying": (
        "a person lying down on the floor.",
        "a person lying on a bed.",
        "a person lying flat with their body stretched out horizontally.",
    ),
    "unknown": (
        "a person kneeling on the ground.",
        "a person squatting down.",
        "a person crouching close to the floor.",
    ),
}


def posture_crop(image, det, threshold):
    # A face alone carries little posture evidence. Keep shoulders and some surrounding context.
    p = det.points
    if max(p[5:7, 2]) < threshold or np.count_nonzero(p[5:, 2] >= threshold) < 3:
        return None
    x1, y1, x2, y2 = det.box
    width, height = x2 - x1, y2 - y1
    if min(width, height) < 16:
        return None
    h, w = image.shape[:2]
    left, top = max(0, floor(x1 - 0.20 * width)), max(0, floor(y1 - 0.10 * height))
    right, bottom = min(w, ceil(x2 + 0.20 * width)), min(h, ceil(y2 + 0.25 * height))
    if min(right - left, bottom - top) < 16:
        return None
    crop = image[top:bottom, left:right]
    # Fit tall full-body and wide reclining crops without stretching their proportions.
    ratio = 224 / max(crop.shape[:2])
    size = tuple(max(1, round(v * ratio)) for v in (crop.shape[1], crop.shape[0]))
    resized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
    canvas: np.ndarray = np.full((224, 224, 3), 127, dtype=np.uint8)
    x, y = (224 - size[0]) // 2, (224 - size[1]) // 2
    canvas[y : y + size[1], x : x + size[0]] = resized[:, :, ::-1]
    return canvas


class VisualPosture:
    def __init__(self, path, device):
        import torch
        from transformers import AutoTokenizer, SiglipModel

        model = SiglipModel.from_pretrained(path, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        texts = [s for pair in POSTURE_TEXT.values() for s in pair]
        tokens = tokenizer(
            texts,
            padding="max_length",
            max_length=model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        )
        with torch.inference_mode():
            features = model.get_text_features(input_ids=tokens.input_ids).pooler_output
            vectors = torch.nn.functional.normalize(features)
            directions = vectors.reshape(len(POSTURE_TEXT), -1, vectors.shape[-1]).mean(1)
            self.text = (directions * model.logit_scale.exp()).to(device)
        self.device = device
        self.vision = model.vision_model.to(device).eval()
        if torch.device(device).type == "cuda":
            self.vision.half()

    def predict(self, image, detections, threshold):
        import torch

        valid = []
        for det in detections:
            crop = posture_crop(image, det, threshold)
            if crop is not None:
                valid.append((det.id, crop))
        result = {}
        labels = tuple(POSTURE_TEXT)
        with torch.inference_mode():
            for start in range(0, len(valid), 8):
                batch = valid[start : start + 8]
                pixels = torch.from_numpy(np.stack([crop for _, crop in batch])).permute(0, 3, 1, 2)
                pixels = pixels.to(self.device, dtype=self.vision.embeddings.patch_embedding.weight.dtype)
                features = self.vision(pixel_values=pixels / 127.5 - 1).pooler_output
                logits = torch.nn.functional.normalize(features.float()) @ self.text.T
                probabilities, winners = logits.softmax(1).max(1)
                for (identity, _), idx, prob in zip(batch, winners.tolist(), probabilities.tolist()):
                    result[identity] = (labels[idx], prob)
        return result
