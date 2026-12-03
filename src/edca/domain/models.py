"""Canonical, vendor-neutral data contracts used by every EDCA stage."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Modality(StrEnum):
    RGB_VIDEO = "rgb_video"
    DEPTH_VIDEO = "depth_video"
    IMAGE_SEQUENCE = "image_sequence"
    STATE = "state"
    ACTION = "action"
    POSE = "pose"
    TIMESTAMP = "timestamp"
    AUDIO = "audio"
    METADATA = "metadata"
    UNKNOWN = "unknown"


class IssueSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    BLOCKER = "blocker"


class CapabilityLevel(StrEnum):
    C0_REGISTERED = "C0_REGISTERED"
    C1_QUALITY_CHECKED = "C1_QUALITY_CHECKED"
    C2_SEMANTIC_READY = "C2_SEMANTIC_READY"
    C3_SENSOR_ALIGNED = "C3_SENSOR_ALIGNED"
    C4_TARGET_READY = "C4_TARGET_READY"


class GateStatus(StrEnum):
    PASS = "pass"
    PENDING = "pending"
    BLOCKED = "blocked"
    NOT_APPLICABLE = "not_applicable"


class ToolVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_id: str
    version: str


class SourceDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    root_uri: str
    source_format: str
    reader: ToolVersion
    profile: ToolVersion


class TaskDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instruction: str | None = None
    task_id: str | None = None
    language: str | None = None


class EmbodimentDescriptor(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str
    device: str | None = None
    robot_type: str | None = None
    target_robot: str | None = None


class StreamDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    source_key: str
    modality: Modality
    role: str
    uri: str
    storage: str
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    fps: float | None = Field(default=None, gt=0)
    clock_domain: str = "unknown"
    timestamps_uri: str | None = None
    required: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: IssueSeverity
    message: str
    source_key: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CapabilityAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: CapabilityLevel = CapabilityLevel.C0_REGISTERED
    gates: dict[str, GateStatus] = Field(
        default_factory=lambda: {
            "registered": GateStatus.PASS,
            "quality_checked": GateStatus.PENDING,
            "semantic_ready": GateStatus.PENDING,
            "sensor_aligned": GateStatus.PENDING,
            "target_ready": GateStatus.PENDING,
        }
    )
    observed_modalities: list[Modality] = Field(default_factory=list)
    missing_for_next_level: list[str] = Field(
        default_factory=lambda: ["quality report has not been produced"]
    )


class QualityAssessmentRef(BaseModel):
    """Summary and durable pointer to the detailed stage-two report."""

    model_config = ConfigDict(extra="forbid")

    status: str
    rule_set_id: str
    rule_set_version: str
    report_uri: str
    issue_count: int = Field(ge=0)
    blocker_count: int = Field(ge=0)


class SemanticAssessmentRef(BaseModel):
    """Pointers to an Agent proposal and its required review task."""

    model_config = ConfigDict(extra="forbid")

    status: str
    proposal_uri: str | None = None
    final_annotation_uri: str | None = None
    review_task_uri: str | None = None
    review_record_uri: str | None = None
    agent_run_uri: str
    confidence: float | None = Field(default=None, ge=0, le=1)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_files_immutable: bool = True
    checksums_sha256: dict[str, str] = Field(default_factory=dict)
    transformations: list[dict[str, Any]] = Field(default_factory=list)
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    episode_id: str
    source: SourceDescriptor
    task: TaskDescriptor
    embodiment: EmbodimentDescriptor
    streams: list[StreamDescriptor]
    frame_count: int | None = Field(default=None, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0)
    capability: CapabilityAssessment = Field(default_factory=CapabilityAssessment)
    quality: QualityAssessmentRef | None = None
    semantic: SemanticAssessmentRef | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    provenance: Provenance = Field(default_factory=Provenance)
    issues: list[Issue] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_stream_names(self) -> CanonicalEpisode:
        names = [stream.name for stream in self.streams]
        if len(names) != len(set(names)):
            raise ValueError("canonical stream names must be unique within an episode")
        return self


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_version: str = "1.0.0"
    dataset_id: str
    source_uri: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    episode_count: int
    reader: ToolVersion
    profile: ToolVersion
    episodes: list[CanonicalEpisode]

    @model_validator(mode="after")
    def count_matches(self) -> DatasetManifest:
        if self.episode_count != len(self.episodes):
            raise ValueError("episode_count does not match episodes")
        return self
