"""Export versioned JSON Schemas from the Pydantic source of truth."""

from __future__ import annotations

import json
from pathlib import Path

from edca.agent import AgentDatasetSummary, AgentRun, ReviewTask, SemanticAnnotation
from edca.domain import CanonicalEpisode, DatasetManifest
from edca.evaluation import AgentTrajectoryEvaluationReport, SemanticEvaluationReport
from edca.export import (
    EdcaBundleManifest,
    ExportEligibilityReport,
    LeRobotExportSummary,
)
from edca.quality import DatasetQualitySummary, QualityReport
from edca.review import ReviewRecord, ReviewWorkspaceSummary


def write_schema(path: Path, schema: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "schemas"
    write_schema(
        root / "canonical_episode.schema.json",
        CanonicalEpisode.model_json_schema(),
    )
    write_schema(
        root / "dataset_manifest.schema.json",
        DatasetManifest.model_json_schema(),
    )
    write_schema(
        root / "quality_report.schema.json",
        QualityReport.model_json_schema(),
    )
    write_schema(
        root / "dataset_quality_summary.schema.json",
        DatasetQualitySummary.model_json_schema(),
    )
    write_schema(
        root / "semantic_annotation.schema.json",
        SemanticAnnotation.model_json_schema(),
    )
    write_schema(
        root / "agent_run.schema.json",
        AgentRun.model_json_schema(),
    )
    write_schema(
        root / "review_task.schema.json",
        ReviewTask.model_json_schema(),
    )
    write_schema(
        root / "agent_dataset_summary.schema.json",
        AgentDatasetSummary.model_json_schema(),
    )
    write_schema(
        root / "review_record.schema.json",
        ReviewRecord.model_json_schema(),
    )
    write_schema(
        root / "review_workspace_summary.schema.json",
        ReviewWorkspaceSummary.model_json_schema(),
    )
    write_schema(
        root / "export_eligibility.schema.json",
        ExportEligibilityReport.model_json_schema(),
    )
    write_schema(
        root / "edca_bundle_manifest.schema.json",
        EdcaBundleManifest.model_json_schema(),
    )
    write_schema(
        root / "lerobot_export_summary.schema.json",
        LeRobotExportSummary.model_json_schema(),
    )
    write_schema(
        root / "semantic_evaluation.schema.json",
        SemanticEvaluationReport.model_json_schema(),
    )
    write_schema(
        root / "agent_trajectory_evaluation.schema.json",
        AgentTrajectoryEvaluationReport.model_json_schema(),
    )
    print(f"Exported schemas to {root}")


if __name__ == "__main__":
    main()
