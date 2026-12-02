"""Export FP32 ONNX and measure frame-level parity at identical input geometry."""

import argparse
import os
from pathlib import Path

import av
import numpy as np

from roomsense.config import load_config
from roomsense.video import file_samples
from tools.evaluate import match_boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    cache = Path(".cache/ultralytics").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(cache), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO

    native = YOLO(str(cfg.pose_weights))
    nms_options = cfg.pose_nms_options()
    path = native.export(format="onnx", imgsz=cfg.imgsz, opset=17, simplify=False, device="cpu", **nms_options)
    exported = YOLO(path, task="pose")
    total, same, keypoints, distance, missed = 0, 0, 0, 0.0, 0
    for video in sorted(args.videos.glob("*.mp4")):
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 4
            for event in file_samples(container, stream, cfg.process_fps, {}):
                a, b = [
                    model(
                        event.image, device="cpu", imgsz=cfg.imgsz, rect=False, conf=cfg.conf,
                        verbose=False, **nms_options,
                    )[0]
                    for model in (native, exported)
                ]
                same += len(a.boxes) == len(b.boxes)
                total += 1
                pairs = match_boxes(a.boxes.xyxy.tolist(), b.boxes.xyxy.tolist())
                missed += len(a.boxes) + len(b.boxes) - 2 * len(pairs)
                for i, j in pairs:
                    k, q = a.keypoints.data[i].numpy(), b.keypoints.data[j].numpy()
                    valid = (k[:, 2] >= cfg.count.kpt_conf) & (q[:, 2] >= cfg.count.kpt_conf)
                    keypoints += int(valid.sum())
                    distance += float(np.linalg.norm(k[valid, :2] - q[valid, :2], axis=1).sum())
        print(f"{video.name}: cumulative {same}/{total} equal counts", flush=True)
    if not total or not keypoints:
        raise ValueError("parity requires frames and matched visible keypoints")
    print(
        f"frames={total} equal_counts={same} unmatched_boxes={missed} visible_keypoints={keypoints} "
        f"mean_distance_px={distance / keypoints:.6f} weights={path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
