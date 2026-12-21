from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .pose import PoseHistory
from .types import EPS, Detection, Person, iou


def distinct_pose_indices(boxes, scores, points, kpt_conf):
    """Remove duplicate poses where an upper-body box nests inside a longer box."""
    sizes = np.maximum(0, boxes[:, 2:] - boxes[:, :2])
    areas = sizes.prod(axis=1)
    upper = points[:, :11]
    kept: list[int] = []
    for index in np.argsort(-scores, kind="stable"):
        if kept:
            low = np.maximum(boxes[kept, :2], boxes[index, :2])
            high = np.minimum(boxes[kept, 2:], boxes[index, 2:])
            intersection = np.maximum(0, high - low).prod(axis=1)
            smaller = np.minimum(areas[kept], areas[index])
            nested = (smaller > 0) & (intersection >= 0.75 * smaller)
            if nested.any():
                neighbors = np.asarray(kept)[nested]
                common = np.minimum(upper[neighbors, :, 2], upper[index, :, 2]) >= kpt_conf
                distances = np.linalg.norm(upper[neighbors, :, :2] - upper[index, :, :2], axis=2)
                scale = np.minimum(sizes[neighbors].max(axis=1), sizes[index].max())
                close = common & (distances <= 0.15 * scale[:, None])
                shared = common.sum(axis=1)
                if np.any((shared >= 4) & (2 * close.sum(axis=1) > shared)):
                    continue
        kept.append(int(index))
    return sorted(kept)


class Detector:
    def __init__(self, cfg, device):
        from ultralytics import YOLO

        if not cfg.pose_weights.is_file():
            raise FileNotFoundError(cfg.pose_weights)
        self.model = YOLO(str(cfg.pose_weights), task="pose")
        if self.model.task != "pose":
            raise ValueError("pose_weights must be a pose checkpoint")
        self.cfg, self.device = cfg, device
        if cfg.pose_nms_iou is not None:
            # Run before the tracking callback so duplicate poses never receive another ID.
            self.model.add_callback("on_predict_postprocess_end", self.suppress_duplicate_poses)

    def suppress_duplicate_poses(self, predictor):
        for index, result in enumerate(predictor.results):
            if len(result.boxes) < 2:
                continue
            boxes = result.boxes.cpu().numpy()
            kept = distinct_pose_indices(
                boxes.xyxy, boxes.conf, result.keypoints.data.cpu().numpy(), self.cfg.count.kpt_conf
            )
            if len(kept) < len(result.boxes):
                predictor.results[index] = result[kept]

    def reset(self):
        for tracker in getattr(self.model.predictor, "trackers", []):
            tracker.reset()

    def detect_coarse_batch(self, frames, *, imgsz: int = 640, conf: float = 0.2):
        if not frames:
            return []
        results = self.model.predict(
            frames,
            imgsz=imgsz,
            conf=conf,
            device=self.device,
            verbose=False,
            save=False,
            classes=[0],
            **self.cfg.pose_nms_options(),
        )
        batches: list[list[Detection]] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                batches.append([])
                continue
            boxes = r.boxes.cpu()
            points = r.keypoints.data.cpu().numpy()
            batches.append([
                Detection(idx, tuple(b), float(c), p)
                for idx, (b, c, p) in enumerate(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), points))
            ])
        return batches

    def detect(self, frame):
        r = self.model.track(
            frame,
            persist=True,
            tracker=self.cfg.tracker,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            device=self.device,
            verbose=False,
            save=False,
            classes=[0],
            **self.cfg.pose_nms_options(),
        )[0]
        if r.boxes.id is None:
            return []
        boxes = r.boxes.cpu()
        points = r.keypoints.data.cpu().numpy()
        return [
            Detection(int(i), tuple(b), float(c), p)
            for i, b, c, p in zip(boxes.id.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist(), points)
        ]


@dataclass
class Track:
    id: int
    since: float
    last: float
    det: Detection
    history: PoseHistory = field(default_factory=PoseHistory)
    pose: str = "unknown"
    pose_conf: float = 0.0


class Counter:
    def __init__(self, cfg: Config, visual_posture=None):
        self.cfg = cfg
        self.visual_posture = visual_posture
        self.active: dict[int, Track] = {}
        self.serial = 0
        self.roi = np.array(cfg.roi_polygon, np.float32)
        self.exclude = [np.array(p, np.float32) for p in cfg.exclusion_zones]

    def accepts(self, d):
        x1, y1, x2, y2 = d.box
        point = ((x1 + x2) / 2, y2)
        return (
            x2 > x1
            and y2 > y1
            and np.count_nonzero(d.points[:, 2] >= self.cfg.count.kpt_conf) >= self.cfg.count.min_keypoints
            and (not self.roi.size or cv2.pointPolygonTest(self.roi, point, False) >= 0)
            and all(cv2.pointPolygonTest(p, point, False) < 0 for p in self.exclude)
        )

    def update(self, t, detections, image=None):
        cfg = self.cfg.count
        current = {d.id: d for d in detections if self.accepts(d)}
        rejected = {d.id for d in detections} - current.keys()
        self.active = {
            i: tr
            for i, tr in self.active.items()
            if i not in rejected
            and (
                t - tr.last <= cfg.max_lost_s + EPS
                or (i in current and t - tr.last <= 1 / self.cfg.process_fps + EPS)
            )
        }
        # Reuse a track only for an unambiguous ID handover, using each old ID at most once.
        old = self.active.keys() - current.keys()
        matches = {
            i: [j for j in old if iou(d.box, self.active[j].det.box) >= cfg.handover_iou]
            for i, d in current.items()
            if i not in self.active
        }
        for i, candidates in matches.items():
            if len(candidates) == 1 and sum(candidates[0] in v for v in matches.values()) == 1:
                self.active[i] = self.active.pop(candidates[0])
        refresh = []
        for i, d in current.items():
            if i not in self.active:
                self.serial += 1
                self.active[i] = Track(self.serial, t, t, d)
            tr = self.active[i]
            if t - tr.last > 1 / self.cfg.process_fps + EPS and t - tr.last > self.cfg.pose.change_s:
                tr.history = PoseHistory()
            if t - tr.history.visual_time >= self.cfg.pose.visual_interval_s - EPS:
                refresh.append(d)
        if self.visual_posture is not None and image is not None and refresh:
            observations = self.visual_posture.predict(image, refresh, cfg.kpt_conf)
            for d in refresh:
                history = self.active[d.id].history
                history.visual = observations.get(d.id)
                history.visual_time = t
        for i, d in current.items():
            tr = self.active[i]
            tr.pose, tr.pose_conf = tr.history.update(t, d, self.cfg.pose, cfg.kpt_conf)
            tr.last, tr.det = t, d
        people = [
            Person(tr.id, tr.since, tr.det.box, tr.det.confidence, tr.pose, tr.pose_conf, i in current)
            for i, tr in self.active.items()
            if tr.last - tr.since >= cfg.min_track_age_s - EPS
        ]
        visible = {self.active[i].id: d for i, d in current.items()}
        return people, visible
