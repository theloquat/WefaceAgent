"""Load and validate versioned quality rules from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edca.errors import QualityError


class MediaRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_duration_seconds: float = Field(gt=0)
    max_decode_frame_delta: int = Field(ge=0)
    black_mean_threshold: float = Field(ge=0, le=255)
    max_black_frame_ratio: float = Field(ge=0, le=1)
    overexposed_pixel_threshold: int = Field(ge=0, le=255)
    overexposed_pixel_ratio_per_frame: float = Field(ge=0, le=1)
    max_overexposed_frame_ratio: float = Field(ge=0, le=1)
    min_laplacian_variance: float = Field(ge=0)
    max_blurry_frame_ratio: float = Field(ge=0, le=1)
    frozen_mad_threshold: float = Field(ge=0)
    max_frozen_pair_ratio: float = Field(ge=0, le=1)
    max_sampled_frames: int = Field(gt=0)
    sample_stride: int = Field(gt=0)


class MultiviewRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_duration_delta_seconds: float = Field(ge=0)
    max_fps_delta: float = Field(ge=0)
    require_same_resolution: bool


class SignalRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_row_count_delta: int = Field(ge=0)
    max_null_ratio: float = Field(ge=0, le=1)
    max_non_finite_ratio: float = Field(ge=0, le=1)
    require_strict_timestamp: bool


class QualityRuleSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_set_id: str
    version: str
    media: MediaRules
    multiview: MultiviewRules
    signals: SignalRules

    @classmethod
    def load(cls, path: Path) -> QualityRuleSet:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            return cls.model_validate(payload)
        except (OSError, yaml.YAMLError, ValidationError) as exc:
            raise QualityError(f"cannot load quality rules '{path}': {exc}") from exc
