"""Human review decisions, diffs and queue contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from edca.agent import SemanticAnnotation
from edca.agent.models import ReanalysisFeedback


class ReviewAction(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    REANALYZE = "reanalyze"


class FieldChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    before: Any = None
    after: Any = None


class ReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_version: str = "0.2.0"
    record_id: str
    episode_id: str
    action: ReviewAction
    reviewer: str
    comment: str | None = None
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    proposal_uri: str | None = None
    final_annotation_uri: str | None = None
    review_record_uri: str | None = None
    validation_valid: bool | None = None
    changes: list[FieldChange] = Field(default_factory=list)
    reanalysis_feedback: ReanalysisFeedback | None = None


class ReviewQueueItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task_instruction: str | None = None
    current_status: str
    review_priority: str | None = None
    review_reasons: list[str] = Field(default_factory=list)
    proposal: SemanticAnnotation | None = None
    proposal_uri: str | None = None
    contact_sheets: dict[str, str] = Field(default_factory=dict)
    available_views: list[str] = Field(default_factory=list)
    evidence_round: int = Field(default=0, ge=0)
    latest_record_uri: str | None = None


class ReviewWorkspaceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary_version: str = "0.2.0"
    dataset_id: str
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    episode_count: int = Field(ge=0)
    pending_count: int = Field(ge=0)
    approved_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    reanalysis_count: int = Field(ge=0)
    records: dict[str, str] = Field(default_factory=dict)
