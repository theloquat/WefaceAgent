"""Raw ingestion contracts intentionally separated from the canonical model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class RawEpisodeRef(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    external_id: str
    source_root: Path
    locator: Path
    metadata: dict[str, Any] = Field(default_factory=dict)


class RawStream(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    uri: str
    storage: str
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    fps: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RawEpisode(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    external_id: str
    dataset_id: str
    source_root: Path
    raw_format: str
    streams: list[RawStream]
    metadata: dict[str, Any] = Field(default_factory=dict)
    frame_count: int | None = None
    duration_seconds: float | None = None


@runtime_checkable
class FormatReader(Protocol):
    reader_id: str
    version: str

    def can_read(self, source: Path) -> bool: ...

    def scan(self, source: Path) -> list[RawEpisodeRef]: ...

    def read(self, ref: RawEpisodeRef) -> RawEpisode: ...
