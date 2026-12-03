"""Persisted contracts for the lightweight internal workbench."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "replay"
    model: str = "qwen2.5vl:3b"
    ollama_url: str = "http://127.0.0.1:11434"
    model_base_url: str | None = None
    structured_output_method: Literal[
        "json_schema", "function_calling", "json_mode"
    ] = "json_schema"
    engine: Literal["langgraph", "native"] = "langgraph"


class WorkbenchEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    level: Literal["info", "success", "warning", "error"] = "info"
    stage: str
    message: str


class ExportRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    export_id: str
    export_type: Literal["edca_bundle", "lerobot_v3"]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    eligible: bool
    episode_count: int = Field(ge=0)
    output_uri: str
    archive_uri: str | None = None
    checks: list[dict[str, Any]] = Field(default_factory=list)


class BatchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_version: str = "0.1.0"
    batch_id: str
    name: str
    source_id: str
    source_uri: str
    profile_id: str
    profile_uri: str
    reader_id: str
    output_uri: str
    stage: str = "draft"
    job_status: Literal["idle", "running", "succeeded", "failed"] = "idle"
    active_operation: str | None = None
    progress: int = Field(default=0, ge=0, le=100)
    status_message: str = "批次已创建，等待导入与质检"
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    preview: dict[str, Any] = Field(default_factory=dict)
    summaries: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    model_settings: ModelSettings | None = None
    events: list[WorkbenchEvent] = Field(default_factory=list)
    exports: list[ExportRecord] = Field(default_factory=list)


class SourceOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    name: str
    path: str
    origin: Literal["sample", "inbox"]
    reader_id: str


class ProfileOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str
    version: str
    reader_id: str
    description: str
    path: str
