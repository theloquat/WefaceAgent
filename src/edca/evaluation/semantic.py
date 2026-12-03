"""Reusable semantic metrics; fixture labels are never presented as production accuracy."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edca.agent import SemanticAnnotation
from edca.agent.tools import write_json
from edca.errors import EdcaError


class SemanticEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    candidate: str
    golden: str


class SemanticEvalSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite_id: str
    fixture_only: bool = True
    cases: list[SemanticEvalCase]


class SemanticCaseMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    outcome_correct: bool
    object_precision: float = Field(ge=0, le=1)
    object_recall: float = Field(ge=0, le=1)
    object_f1: float = Field(ge=0, le=1)
    segment_precision: float = Field(ge=0, le=1)
    segment_recall: float = Field(ge=0, le=1)
    segment_f1: float = Field(ge=0, le=1)
    mean_temporal_iou: float = Field(ge=0, le=1)


class SemanticEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "0.1.0"
    suite_id: str
    fixture_only: bool
    case_count: int = Field(ge=0)
    outcome_accuracy: float = Field(ge=0, le=1)
    object_f1: float = Field(ge=0, le=1)
    segment_f1: float = Field(ge=0, le=1)
    mean_temporal_iou: float = Field(ge=0, le=1)
    cases: list[SemanticCaseMetrics]
    disclaimer: str


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 1.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    intersection = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    return intersection / union if union else 0.0


def _objects(annotation: SemanticAnnotation) -> set[str]:
    return {item.strip().casefold() for item in annotation.objects if item.strip()}


def _case(
    case_id: str,
    candidate: SemanticAnnotation,
    golden: SemanticAnnotation,
) -> SemanticCaseMetrics:
    candidate_objects = _objects(candidate)
    golden_objects = _objects(golden)
    object_tp = len(candidate_objects & golden_objects)
    object_precision = _ratio(object_tp, len(candidate_objects))
    object_recall = _ratio(object_tp, len(golden_objects))

    available = set(range(len(candidate.segments)))
    matched_ious: list[float] = []
    for expected in golden.segments:
        options = [
            (
                index,
                _iou(
                    observed.start_seconds,
                    observed.end_seconds,
                    expected.start_seconds,
                    expected.end_seconds,
                ),
            )
            for index, observed in enumerate(candidate.segments)
            if index in available and observed.label == expected.label
        ]
        if not options:
            continue
        index, score = max(options, key=lambda item: item[1])
        if score > 0:
            available.remove(index)
            matched_ious.append(score)
    segment_tp = len(matched_ious)
    segment_precision = _ratio(segment_tp, len(candidate.segments))
    segment_recall = _ratio(segment_tp, len(golden.segments))
    return SemanticCaseMetrics(
        case_id=case_id,
        outcome_correct=candidate.outcome == golden.outcome,
        object_precision=object_precision,
        object_recall=object_recall,
        object_f1=_f1(object_precision, object_recall),
        segment_precision=segment_precision,
        segment_recall=segment_recall,
        segment_f1=_f1(segment_precision, segment_recall),
        mean_temporal_iou=(sum(matched_ious) / len(matched_ious) if matched_ious else 0.0),
    )


def evaluate_semantics(
    suite_path: Path,
    output: Path,
) -> SemanticEvaluationReport:
    suite_path = suite_path.expanduser().resolve()
    try:
        suite = SemanticEvalSuite.model_validate(
            yaml.safe_load(suite_path.read_text(encoding="utf-8"))
        )
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise EdcaError(f"cannot load semantic evaluation suite '{suite_path}': {exc}") from exc
    base = suite_path.parent
    metrics: list[SemanticCaseMetrics] = []
    for case in suite.cases:
        candidate_path = Path(case.candidate)
        golden_path = Path(case.golden)
        if not candidate_path.is_absolute():
            candidate_path = (base / candidate_path).resolve()
        if not golden_path.is_absolute():
            golden_path = (base / golden_path).resolve()
        try:
            candidate = SemanticAnnotation.model_validate_json(
                candidate_path.read_text(encoding="utf-8")
            )
            golden = SemanticAnnotation.model_validate_json(golden_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EdcaError(
                f"cannot load semantic evaluation case '{case.case_id}': {exc}"
            ) from exc
        metrics.append(_case(case.case_id, candidate, golden))
    count = len(metrics)
    report = SemanticEvaluationReport(
        suite_id=suite.suite_id,
        fixture_only=suite.fixture_only,
        case_count=count,
        outcome_accuracy=sum(item.outcome_correct for item in metrics) / count if count else 0,
        object_f1=sum(item.object_f1 for item in metrics) / count if count else 0,
        segment_f1=sum(item.segment_f1 for item in metrics) / count if count else 0,
        mean_temporal_iou=(sum(item.mean_temporal_iou for item in metrics) / count if count else 0),
        cases=metrics,
        disclaimer=(
            "Metrics describe the supplied evaluation suite. When fixture_only=true, "
            "they validate metric implementation and must not be reported as real model "
            "or production accuracy."
        ),
    )
    output = output.expanduser().resolve()
    write_json(output / "semantic_evaluation.json", report.model_dump(mode="json"))
    return report
