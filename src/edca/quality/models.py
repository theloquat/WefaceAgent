"""Versioned, evidence-oriented contracts for deterministic quality checks."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from edca.domain import CapabilityLevel, IssueSeverity


class QualityStatus(StrEnum):
    PASS = "pass"
    WARNING = "warning"
    BLOCKED = "blocked"


class CheckStatus(StrEnum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: str
    value: float | int | str | bool | None = None
    threshold: float | int | str | bool | None = None
    frame_index: int | None = Field(default=None, ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0)
    artifact_uri: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class QualityIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: IssueSeverity
    message: str
    stream_name: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    recommendation: str


class RuleCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_id: str
    status: CheckStatus
    stream_name: str | None = None
    metrics: dict[str, float | int | str | bool | None] = Field(default_factory=dict)


class MediaMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_name: str
    uri: str
    codec: str | None = None
    container: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration_seconds: float | None = None
    declared_frame_count: int | None = None
    decoded_frame_count: int = Field(ge=0)
    sampled_frame_count: int = Field(ge=0)
    black_frame_ratio: float | None = None
    overexposed_frame_ratio: float | None = None
    blurry_frame_ratio: float | None = None
    frozen_pair_ratio: float | None = None


class SignalMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_name: str
    uri: str
    source_column: str
    row_count: int = Field(ge=0)
    null_ratio: float
    finite_ratio: float | None = None
    strictly_monotonic: bool | None = None
    observed_shape: list[int] | None = None


class QualityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "0.1.0"
    episode_id: str
    source_manifest_uri: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    rule_set_id: str
    rule_set_version: str
    status: QualityStatus
    capability_before: CapabilityLevel
    capability_after: CapabilityLevel
    checks: list[RuleCheck] = Field(default_factory=list)
    issues: list[QualityIssue] = Field(default_factory=list)
    media: list[MediaMetrics] = Field(default_factory=list)
    signals: list[SignalMetrics] = Field(default_factory=list)


class DatasetQualitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary_version: str = "0.1.0"
    dataset_id: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    rule_set_id: str
    rule_set_version: str
    episode_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    blocked_count: int = Field(ge=0)
    issue_counts_by_code: dict[str, int] = Field(default_factory=dict)
    reports: dict[str, str] = Field(default_factory=dict)


class EvaluationCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    expected_issue_codes: list[str]
    observed_issue_codes: list[str]
    true_positives: list[str]
    false_positives: list[str]
    false_negatives: list[str]


class QualityEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_version: str = "0.1.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    rule_set_id: str
    rule_set_version: str
    case_count: int = Field(ge=0)
    precision: float
    recall: float
    cases: list[EvaluationCaseResult]
