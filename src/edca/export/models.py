"""Capability-aware export reports and manifests."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field


class EligibilityCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: str
    passed: bool
    required: bool = True
    message: str


class ExportEligibilityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "0.1.0"
    export_type: str
    dataset_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    eligible: bool
    checks: list[EligibilityCheck]
    episode_ids: list[str]
    output_uri: str | None = None
    disclaimer: str


class BundleEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    directory: str
    annotation_uri: str
    quality_report_uri: str
    review_record_uri: str
    stream_count: int = Field(ge=0)


class EdcaBundleManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle_version: str = "1.0.0"
    dataset_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    episodes: list[BundleEpisode]
    checksums_sha256: dict[str, str]


class LeRobotExportSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    export_version: str = "0.1.0"
    dataset_id: str
    episode_count: int = Field(ge=0)
    frame_count: int = Field(ge=0)
    task_count: int = Field(ge=0)
    roundtrip_valid: bool
    annotation_sidecar_uri: str
    capability_statement: str
