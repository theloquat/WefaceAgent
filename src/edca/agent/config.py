"""Agent policy is explicit and versioned instead of hidden in prompts."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edca.errors import AgentError


class SamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames_per_view: int = Field(ge=2, le=20)
    contact_sheet_columns: int = Field(ge=1, le=8)
    thumbnail_width: int = Field(ge=64, le=1024)
    boundary_window_seconds: float = Field(gt=0)
    boundary_sample_step_seconds: float = Field(gt=0)


class ConfidenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_threshold: float = Field(ge=0, le=1)
    task_recovery_cap: float = Field(ge=0, le=1)
    cross_view_conflict_cap: float = Field(ge=0, le=1)


class AdaptiveEvidenceConfig(BaseModel):
    """Cost and safety budget for the v1.2 adaptive evidence loop."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    trigger_confidence: float = Field(default=0.76, ge=0, le=1)
    verifier_apply_threshold: float = Field(default=0.80, ge=0, le=1)
    max_initial_vlm_calls: int = Field(default=3, ge=1, le=5)
    max_verification_views: int = Field(default=2, ge=1, le=3)
    max_evidence_rounds: int = Field(default=2, ge=1, le=3)
    max_tool_calls_per_round: int = Field(default=3, ge=1, le=8)
    max_added_frames_per_episode: int = Field(default=18, ge=1, le=60)
    dense_window_seconds: float = Field(default=1.2, gt=0, le=5)
    dense_sample_fps: float = Field(default=6, gt=0, le=15)
    motion_peak_count: int = Field(default=3, ge=1, le=8)


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str
    version: str
    prompt_version: str
    max_model_attempts: int = Field(ge=1, le=3)
    require_human_confirmation: bool = True
    sampling: SamplingConfig
    confidence: ConfidenceConfig
    adaptive_evidence: AdaptiveEvidenceConfig = Field(default_factory=AdaptiveEvidenceConfig)

    @classmethod
    def load(cls, path: Path) -> AgentConfig:
        try:
            return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValidationError) as exc:
            raise AgentError(f"cannot load Agent config '{path}': {exc}") from exc
