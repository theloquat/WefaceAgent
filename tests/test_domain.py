from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from edca.agent import AgentDatasetSummary, AgentRun, ReviewTask, SemanticAnnotation
from edca.domain import (
    CanonicalEpisode,
    DatasetManifest,
    EmbodimentDescriptor,
    Modality,
    SourceDescriptor,
    StreamDescriptor,
    TaskDescriptor,
    ToolVersion,
)
from edca.evaluation import AgentTrajectoryEvaluationReport, SemanticEvaluationReport
from edca.export import (
    EdcaBundleManifest,
    ExportEligibilityReport,
    LeRobotExportSummary,
)
from edca.quality import DatasetQualitySummary, QualityReport
from edca.review import ReviewRecord, ReviewWorkspaceSummary


def test_canonical_episode_rejects_duplicate_stream_names() -> None:
    source = SourceDescriptor(
        dataset_id="d",
        root_uri="/tmp/d",
        source_format="test",
        reader=ToolVersion(tool_id="r", version="1"),
        profile=ToolVersion(tool_id="p", version="1"),
    )
    stream = StreamDescriptor(
        name="camera.head.rgb",
        source_key="head.mp4",
        modality=Modality.RGB_VIDEO,
        role="head",
        uri="/tmp/head.mp4",
        storage="mp4",
    )
    with pytest.raises(ValidationError, match="stream names must be unique"):
        CanonicalEpisode(
            episode_id="e",
            source=source,
            task=TaskDescriptor(),
            embodiment=EmbodimentDescriptor(kind="human_demonstration"),
            streams=[stream, stream],
        )


def test_exported_json_schemas_match_pydantic_models() -> None:
    cases = [
        (
            Path("schemas/canonical_episode.schema.json"),
            CanonicalEpisode.model_json_schema(),
        ),
        (
            Path("schemas/dataset_manifest.schema.json"),
            DatasetManifest.model_json_schema(),
        ),
        (
            Path("schemas/quality_report.schema.json"),
            QualityReport.model_json_schema(),
        ),
        (
            Path("schemas/dataset_quality_summary.schema.json"),
            DatasetQualitySummary.model_json_schema(),
        ),
        (
            Path("schemas/semantic_annotation.schema.json"),
            SemanticAnnotation.model_json_schema(),
        ),
        (
            Path("schemas/agent_run.schema.json"),
            AgentRun.model_json_schema(),
        ),
        (
            Path("schemas/review_task.schema.json"),
            ReviewTask.model_json_schema(),
        ),
        (
            Path("schemas/agent_dataset_summary.schema.json"),
            AgentDatasetSummary.model_json_schema(),
        ),
        (
            Path("schemas/review_record.schema.json"),
            ReviewRecord.model_json_schema(),
        ),
        (
            Path("schemas/review_workspace_summary.schema.json"),
            ReviewWorkspaceSummary.model_json_schema(),
        ),
        (
            Path("schemas/export_eligibility.schema.json"),
            ExportEligibilityReport.model_json_schema(),
        ),
        (
            Path("schemas/edca_bundle_manifest.schema.json"),
            EdcaBundleManifest.model_json_schema(),
        ),
        (
            Path("schemas/lerobot_export_summary.schema.json"),
            LeRobotExportSummary.model_json_schema(),
        ),
        (
            Path("schemas/semantic_evaluation.schema.json"),
            SemanticEvaluationReport.model_json_schema(),
        ),
        (
            Path("schemas/agent_trajectory_evaluation.schema.json"),
            AgentTrajectoryEvaluationReport.model_json_schema(),
        ),
    ]
    for path, expected in cases:
        assert json.loads(path.read_text(encoding="utf-8")) == expected
