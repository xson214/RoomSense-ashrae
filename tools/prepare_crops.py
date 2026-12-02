"""Export visible apparel crops from a separate training or validation recording."""

import argparse
import csv
from pathlib import Path

import av
import cv2

from roomsense.attributes import regions
from roomsense.config import load_config
from roomsense.pipeline import Pipeline
from roomsense.video import file_samples


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("dest", type=Path, help="new folder for this recording")
    cli.add_argument("--device", default="auto")
    args = cli.parse_args()
    cfg = load_config()
    pipeline = Pipeline(cfg, args.device)
    args.dest.mkdir(parents=True, exist_ok=False)
    last: dict[int, float] = {}
    with (
        av.open(str(args.video)) as container,
        (args.dest / "review.csv").open("w", newline="", encoding="utf-8") as f,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ("source", "time_s", "track", "field", "file", "suggested", "score", "reviewed_label")
        )
        for event in file_samples(container, container.streams.video[0], cfg.process_fps, {}):
            for det in pipeline.detector.detect(event.image):
                if event.time - last.get(det.id, -float("inf")) < cfg.attributes.every_s - 1e-8:
                    continue
                last[det.id] = event.time
                crops = regions(event.image, det, cfg.attributes, cfg.count.kpt_conf)
                labels = pipeline.predict_clothing(event.image, det, crops)
                for group, crop in crops.items():
                    name = ""
                    if crop is not None:
                        name = f"{event.time:.3f}_{det.id}_{group}.jpg"
                        if not cv2.imwrite(str(args.dest / name), crop):
                            raise OSError(f"cannot write {name}")
                    writer.writerow((args.video.name, event.time, det.id, group, name, *labels[group], ""))


if __name__ == "__main__":
    main()
