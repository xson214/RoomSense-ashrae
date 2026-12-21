from pathlib import Path
from typing import Annotated

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    field_validator,
)

Prob = Annotated[float, Field(ge=0, le=1)]
Slug = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")]
Polygon = list[tuple[float, float]]
DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Count(Settings):
    min_track_age_s: NonNegativeFloat
    max_lost_s: NonNegativeFloat
    min_keypoints: Annotated[int, Field(ge=1, le=17)]
    kpt_conf: Prob
    handover_iou: Prob


class Peak(Settings):
    median_window_s: NonNegativeFloat
    min_hold_s: NonNegativeFloat
    max_gap_s: PositiveFloat


class Pose(Settings):
    visual_weights: Path | None = None
    visual_interval_s: PositiveFloat = 0.4
    weak_lying_ar: PositiveFloat
    lying_angle: PositiveFloat
    lying_ar: PositiveFloat
    tilted_angle: PositiveFloat
    sitting_knee: PositiveFloat
    sitting_thigh: PositiveFloat
    speed_threshold: PositiveFloat
    speed_window_s: PositiveFloat
    walking_hold_s: NonNegativeFloat
    smooth_s: PositiveFloat
    change_s: NonNegativeFloat


class Sizes(Settings):
    upper: PositiveInt
    lower: PositiveInt
    footwear: PositiveInt


class Attributes(Settings):
    every_s: PositiveFloat
    min_conf: Prob
    margin: NonNegativeFloat
    foot_scale: PositiveFloat
    min_crop_px: Sizes
    max_votes: PositiveInt | None = None


class Quality(Settings):
    dark_luma: Annotated[int, Field(ge=0, le=255)]
    dark_fraction: Prob
    dropped_fraction: Prob


class Config(Settings):
    room_id: Slug
    camera_id: Slug
    process_fps: PositiveFloat
    window_s: PositiveFloat
    pose_weights: Path
    attribute_weights: Path
    garment_parser_weights: Path | None = None
    classifier_weights: dict[str, Path] | None = None
    tracker: str
    imgsz: PositiveInt
    conf: Prob
    pose_nms_iou: Prob | None = None
    roi_polygon: Polygon
    exclusion_zones: list[Polygon]
    count: Count
    peak: Peak
    pose: Pose
    attributes: Attributes
    quality: Quality

    def pose_nms_options(self) -> dict:
        if self.pose_nms_iou is None:
            return {}
        return {"nms": None, "iou": self.pose_nms_iou}

    @field_validator("classifier_weights")
    @classmethod
    def classifiers(cls, value):
        if value is not None and set(value) != {"upper", "lower", "footwear"}:
            raise ValueError("classifier_weights requires upper, lower and footwear")
        return value

    @field_validator("roi_polygon")
    @classmethod
    def valid_roi(cls, value):
        if value and len(value) < 3:
            raise ValueError("roi_polygon requires at least three vertices")
        return value

    @field_validator("exclusion_zones")
    @classmethod
    def valid_zones(cls, value):
        if any(len(p) < 3 for p in value):
            raise ValueError("each exclusion zone requires at least three vertices")
        return value


def load_config(path=DEFAULT) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
