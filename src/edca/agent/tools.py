"""Deterministic tools used by the Agent and independently unit-testable."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from edca.agent.config import AgentConfig
from edca.agent.models import (
    AnnotationValidation,
    EpisodeInspection,
    ReviewPriority,
    ReviewReason,
    ReviewTask,
    SemanticAnnotation,
)
from edca.domain import CanonicalEpisode, CapabilityLevel, Modality
from edca.errors import AgentError
from edca.quality import QualityReport


def inspect_episode(episode: CanonicalEpisode) -> EpisodeInspection:
    video_views = [
        stream.name
        for stream in episode.streams
        if stream.modality in {Modality.RGB_VIDEO, Modality.DEPTH_VIDEO}
    ]
    duration = episode.duration_seconds
    if duration is None and episode.quality is not None:
        try:
            report = load_quality_report(Path(episode.quality.report_uri))
            durations = [
                item.duration_seconds for item in report.media if item.duration_seconds is not None
            ]
            duration = max(durations) if durations else None
        except AgentError:
            duration = None
    modalities = sorted({stream.modality.value for stream in episode.streams})
    return EpisodeInspection(
        episode_id=episode.episode_id,
        capability_level=episode.capability.level.value,
        quality_status=episode.quality.status if episode.quality else None,
        task_instruction=episode.task.instruction,
        duration_seconds=duration or 0,
        video_views=video_views,
        modalities=modalities,
        has_state=Modality.STATE.value in modalities,
        has_action=Modality.ACTION.value in modalities,
        has_timestamp=Modality.TIMESTAMP.value in modalities,
    )


def load_quality_report(path: Path) -> QualityReport:
    try:
        return QualityReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AgentError(f"cannot load quality report '{path}': {exc}") from exc


def validate_annotation(
    annotation: SemanticAnnotation,
    inspection: EpisodeInspection,
    config: AgentConfig,
) -> AnnotationValidation:
    errors: list[str] = []
    warnings: list[str] = []
    known_views = set(inspection.video_views)
    if not annotation.task_description.strip():
        errors.append("task_description is empty")
    previous_end = 0.0
    for index, segment in enumerate(annotation.segments):
        if segment.end_seconds > inspection.duration_seconds + 0.05:
            errors.append(f"segment[{index}] exceeds Episode duration")
        if segment.start_seconds < previous_end - 1e-6:
            errors.append(f"segment[{index}] overlaps the previous segment")
        unknown = set(segment.evidence_views) - known_views
        if unknown:
            errors.append(f"segment[{index}] references unknown views: {sorted(unknown)}")
        previous_end = segment.end_seconds
    if not annotation.segments:
        warnings.append("no temporal segments were proposed")
    assessment_views = {item.stream_name for item in annotation.view_assessments}
    unknown_assessments = assessment_views - known_views
    if unknown_assessments:
        errors.append(f"view assessments reference unknown views: {sorted(unknown_assessments)}")

    outcomes = [item.outcome for item in annotation.view_assessments]
    if outcomes:
        majority = Counter(outcomes).most_common(1)[0][1]
        view_consistency = majority / len(outcomes)
    else:
        view_consistency = 0.5 if len(known_views) > 1 else 1.0
        if len(known_views) > 1:
            warnings.append("multi-view Episode has no per-view assessments")
    structure_score = 1.0 if not errors else max(0.0, 1 - 0.25 * len(errors))
    quality_score = 1.0 if inspection.quality_status == "pass" else 0.8
    composite = (
        0.5 * annotation.overall_confidence
        + 0.2 * structure_score
        + 0.2 * view_consistency
        + 0.1 * quality_score
    )
    if not inspection.task_instruction:
        composite = min(composite, config.confidence.task_recovery_cap)
        warnings.append("source task instruction is missing and requires confirmation")
    if view_consistency < 1:
        composite = min(composite, config.confidence.cross_view_conflict_cap)
        warnings.append("per-view outcomes conflict")
    return AnnotationValidation(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        known_views=sorted(known_views),
        structure_score=structure_score,
        view_consistency_score=view_consistency,
        composite_confidence=max(0.0, min(composite, 1.0)),
    )


def create_review_task(
    episode: CanonicalEpisode,
    validation: AnnotationValidation | None,
    *,
    run_id: str,
    proposal_uri: str | None,
    evidence_manifest_uri: str | None,
    review_threshold: float,
    model_failed: bool = False,
) -> ReviewTask:
    reasons: list[ReviewReason] = []
    priority = ReviewPriority.NORMAL
    if model_failed:
        priority = ReviewPriority.HIGH
        reasons.append(
            ReviewReason(
                code="MODEL_OUTPUT_FAILED",
                message="VLM output remained invalid after the configured retry.",
            )
        )
    if not episode.task.instruction:
        priority = ReviewPriority.HIGH
        reasons.append(
            ReviewReason(
                code="SOURCE_TASK_MISSING",
                message="Task description was generated from video and must be confirmed.",
            )
        )
    if validation is not None:
        if not validation.valid:
            priority = ReviewPriority.HIGH
            reasons.append(
                ReviewReason(
                    code="ANNOTATION_SCHEMA_INVALID",
                    message="; ".join(validation.errors),
                )
            )
        if validation.view_consistency_score < 1:
            priority = ReviewPriority.HIGH
            reasons.append(
                ReviewReason(
                    code="CROSS_VIEW_CONFLICT",
                    message="Different video views produced conflicting outcomes.",
                )
            )
        if validation.composite_confidence < review_threshold:
            priority = ReviewPriority.HIGH
            reasons.append(
                ReviewReason(
                    code="LOW_COMPOSITE_CONFIDENCE",
                    message=(
                        f"Composite confidence is {validation.composite_confidence:.3f}; "
                        "review task semantics and phase boundaries."
                    ),
                )
            )
    if not reasons:
        reasons.append(
            ReviewReason(
                code="HUMAN_CONFIRMATION_REQUIRED",
                message="PoC policy requires confirmation before a proposal becomes ground truth.",
            )
        )
    return ReviewTask(
        review_id=f"review__{run_id}",
        episode_id=episode.episode_id,
        priority=priority,
        reasons=reasons,
        proposal_uri=proposal_uri,
        evidence_manifest_uri=evidence_manifest_uri,
    )


def require_c1(episode: CanonicalEpisode) -> None:
    if episode.capability.level != CapabilityLevel.C1_QUALITY_CHECKED:
        raise AgentError(
            f"Episode '{episode.episode_id}' is {episode.capability.level}; "
            "semantic Agent requires C1_QUALITY_CHECKED"
        )


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
