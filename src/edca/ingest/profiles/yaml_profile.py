"""Declarative dataset profiles keep vendor semantics out of format readers."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edca.domain import (
    EmbodimentDescriptor,
    Issue,
    IssueSeverity,
    Modality,
    StreamDescriptor,
    TaskDescriptor,
)
from edca.errors import ProfileError
from edca.ingest.contracts import RawEpisode, RawStream


class StreamRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    match: str
    canonical_name: str
    modality: Modality
    role: str
    required: bool = False


class ProfileDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: str
    version: str
    reader: str
    description: str = ""
    task_paths: list[str] = Field(default_factory=list)
    task_id_paths: list[str] = Field(default_factory=list)
    robot_type_paths: list[str] = Field(default_factory=list)
    embodiment: dict[str, Any]
    unmapped_policy: Literal["preserve", "drop", "error"] = "preserve"
    stream_rules: list[StreamRule]


class YamlDatasetProfile:
    def __init__(self, definition: ProfileDefinition, source_path: Path | None = None):
        self.definition = definition
        self.source_path = source_path

    @property
    def profile_id(self) -> str:
        return self.definition.profile_id

    @property
    def version(self) -> str:
        return self.definition.version

    @property
    def reader_id(self) -> str:
        return self.definition.reader

    @classmethod
    def load(cls, path: Path) -> YamlDatasetProfile:
        path = path.expanduser().resolve()
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            definition = ProfileDefinition.model_validate(payload)
        except (OSError, yaml.YAMLError, ValidationError) as exc:
            raise ProfileError(f"invalid profile '{path}': {exc}") from exc
        return cls(definition, source_path=path)

    def map_task(self, raw: RawEpisode) -> TaskDescriptor:
        instruction = self._first_value(raw.metadata, self.definition.task_paths)
        task_id = self._first_value(raw.metadata, self.definition.task_id_paths)
        return TaskDescriptor(
            instruction=str(instruction) if instruction is not None else None,
            task_id=str(task_id) if task_id is not None else None,
        )

    def map_embodiment(self, raw: RawEpisode) -> EmbodimentDescriptor:
        payload = dict(self.definition.embodiment)
        robot_type = self._first_value(raw.metadata, self.definition.robot_type_paths)
        if robot_type is not None:
            payload["robot_type"] = str(robot_type)
        return EmbodimentDescriptor.model_validate(payload)

    def map_streams(self, raw: RawEpisode) -> tuple[list[StreamDescriptor], list[Issue]]:
        mapped: list[StreamDescriptor] = []
        issues: list[Issue] = []
        matched_rule_indexes: set[int] = set()

        for raw_stream in raw.streams:
            match = self._match_rule(raw_stream)
            if match is None:
                self._handle_unmapped(raw_stream, mapped, issues)
                continue
            index, rule = match
            matched_rule_indexes.add(index)
            context = self._template_context(raw_stream.key)
            mapped.append(
                StreamDescriptor(
                    name=rule.canonical_name.format(**context),
                    source_key=raw_stream.key,
                    modality=rule.modality,
                    role=rule.role.format(**context),
                    uri=raw_stream.uri,
                    storage=raw_stream.storage,
                    dtype=raw_stream.dtype,
                    shape=raw_stream.shape,
                    fps=raw_stream.fps,
                    required=rule.required,
                    metadata=raw_stream.metadata,
                )
            )

        for index, rule in enumerate(self.definition.stream_rules):
            if rule.required and index not in matched_rule_indexes:
                issues.append(
                    Issue(
                        code="PROFILE_REQUIRED_STREAM_MISSING",
                        severity=IssueSeverity.ERROR,
                        message=(
                            f"profile '{self.profile_id}' requires a stream matching '{rule.match}'"
                        ),
                        source_key=rule.match,
                    )
                )

        return mapped, issues

    def _match_rule(self, stream: RawStream) -> tuple[int, StreamRule] | None:
        for index, rule in enumerate(self.definition.stream_rules):
            if fnmatch.fnmatchcase(stream.key, rule.match):
                return index, rule
        return None

    def _handle_unmapped(
        self,
        raw_stream: RawStream,
        mapped: list[StreamDescriptor],
        issues: list[Issue],
    ) -> None:
        policy = self.definition.unmapped_policy
        if policy == "drop":
            issues.append(
                Issue(
                    code="PROFILE_STREAM_DROPPED",
                    severity=IssueSeverity.WARNING,
                    message=f"unmapped stream '{raw_stream.key}' was dropped by profile",
                    source_key=raw_stream.key,
                )
            )
            return
        if policy == "error":
            issues.append(
                Issue(
                    code="PROFILE_STREAM_UNMAPPED",
                    severity=IssueSeverity.ERROR,
                    message=f"stream '{raw_stream.key}' has no profile rule",
                    source_key=raw_stream.key,
                )
            )
            return

        safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw_stream.key)
        mapped.append(
            StreamDescriptor(
                name=f"raw.{safe_name}",
                source_key=raw_stream.key,
                modality=Modality.UNKNOWN,
                role="unmapped",
                uri=raw_stream.uri,
                storage=raw_stream.storage,
                dtype=raw_stream.dtype,
                shape=raw_stream.shape,
                fps=raw_stream.fps,
                metadata=raw_stream.metadata,
            )
        )
        issues.append(
            Issue(
                code="PROFILE_STREAM_PRESERVED_UNMAPPED",
                severity=IssueSeverity.WARNING,
                message=(
                    f"stream '{raw_stream.key}' was preserved without assigning physical semantics"
                ),
                source_key=raw_stream.key,
            )
        )

    @staticmethod
    def _template_context(source_key: str) -> dict[str, str]:
        return {
            "source": source_key,
            "suffix": source_key.rsplit(".", 1)[-1],
            "stem": Path(source_key).stem,
        }

    @staticmethod
    def _first_value(data: dict[str, Any], paths: list[str]) -> Any:
        for path in paths:
            current: Any = data
            for part in path.split("."):
                if isinstance(current, dict) and part in current:
                    current = current[part]
                elif isinstance(current, list) and part.isdigit():
                    index = int(part)
                    if index >= len(current):
                        current = None
                        break
                    current = current[index]
                else:
                    current = None
                    break
            if current not in (None, ""):
                return current
        return None


class ProfileCatalog:
    def __init__(self, profiles: list[YamlDatasetProfile]):
        self._profiles = {profile.profile_id: profile for profile in profiles}

    @classmethod
    def from_directory(cls, directory: Path) -> ProfileCatalog:
        directory = directory.expanduser().resolve()
        profiles = [YamlDatasetProfile.load(path) for path in sorted(directory.glob("*.yaml"))]
        return cls(profiles)

    def list(self) -> list[YamlDatasetProfile]:
        return [self._profiles[key] for key in sorted(self._profiles)]

    def get(self, profile_id: str) -> YamlDatasetProfile:
        try:
            return self._profiles[profile_id]
        except KeyError as exc:
            raise ProfileError(f"unknown profile '{profile_id}'") from exc
