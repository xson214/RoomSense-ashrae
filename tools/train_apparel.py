"""Train a classifier on reviewed crops organized as train/<class>, val/<class>."""

import argparse
import random
from pathlib import Path

from roomsense.types import CLASSES


def reduce_detail(image):
    from PIL import Image

    scale = random.uniform(0.35, 0.8)
    smaller = tuple(max(1, int(dim * scale)) for dim in image.size)
    return image.resize(smaller, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=CLASSES)
    cli.add_argument("data", type=Path)
    cli.add_argument("--base", required=True, type=Path, help="local yolo26n-cls.pt")
    cli.add_argument("--epochs", type=int, default=50)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    for split in ("train", "val"):
        parts = {p.name: p for p in (args.data / split).iterdir() if p.is_dir()}
        if set(parts) != set(CLASSES[args.group]):
            cli.error(f"{split} must contain exactly {CLASSES[args.group]}")
        for path in parts.values():
            if not any(f.suffix.lower() in {".jpeg", ".jpg", ".png", ".webp"} for f in path.iterdir()):
                cli.error(f"no reviewed images in {path}")
    if not args.base.is_file():
        cli.error("--base must point to a local classification checkpoint")
    from torchvision import transforms
    from ultralytics.models.yolo.classify import ClassificationTrainer

    from ultralytics import YOLO

    class ApparelTrainer(ClassificationTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                dataset.torch_transforms = transforms.Compose(
                    [
                        transforms.ColorJitter(brightness=0.25, contrast=0.25),
                        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.15),
                        transforms.RandomApply([reduce_detail], p=0.2),
                        dataset.torch_transforms,
                    ]
                )
            return dataset

    model = YOLO(str(args.base))
    if model.task != "classify":
        cli.error("--base must be a classification checkpoint")
    model.train(
        trainer=ApparelTrainer,
        data=str(args.data.resolve()),
        imgsz=224,
        epochs=args.epochs,
        device=args.device,
        workers=0,
        project=str(Path("runs/attributes").resolve()),
        name=args.group,
        auto_augment="randaugment",
        hsv_v=0.4,
        seed=0,
    )


if __name__ == "__main__":
    main()
