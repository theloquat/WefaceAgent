"""Compose deterministic checks and enforce the C0 -> C1 gate."""

from __future__ import annotations

from pathlib import Path

from edca.domain import (
    CanonicalEpisode,
    CapabilityLevel,
    GateStatus,
    IssueSeverity,
    Modality,
)
from edca.quality.config import QualityRuleSet
from edca.quality.media import analyze_media
from edca.quality.models import (
    CheckStatus,
    Evidence,
    QualityIssue,
    QualityReport,
    QualityStatus,
    RuleCheck,
)
from edca.quality.signals import analyze_signals


def _structural_issues(episode: CanonicalEpisode) -> list[QualityIssue]:
    result = []
    for issue in episode.issues:
        result.append(
            QualityIssue(
                code=issue.code,
                severity=issue.severity,
                message=issue.message,
                stream_name=issue.source_key,
                evidence=[
                    Evidence(
                        metric="ingestion_profile",
                        value="failed",
                        threshold="pass",
                        details=issue.details,
                    )
                ],
                recommendation="Correct the source export or dataset profile before continuing.",
            )
        )
    return result


def _multiview_checks(
    media: list,
    rules: QualityRuleSet,
) -> tuple[list[RuleCheck], list[QualityIssue]]:
    checks: list[RuleCheck] = []
    issues: list[QualityIssue] = []
    if len(media) < 2:
        return [
            RuleCheck(
                rule_id="multiview.consistency",
                status=CheckStatus.NOT_APPLICABLE,
                metrics={"video_stream_count": len(media)},
            )
        ], []

    durations = [item.duration_seconds for item in media if item.duration_seconds is not None]
    fps_values = [item.fps for item in media if item.fps is not None]
    resolutions = {
        (item.width, item.height)
        for item in media
        if item.width is not None and item.height is not None
    }
    duration_delta = max(durations) - min(durations) if len(durations) >= 2 else None
    fps_delta = max(fps_values) - min(fps_values) if len(fps_values) >= 2 else None
    if duration_delta is not None and duration_delta > rules.multiview.max_duration_delta_seconds:
        issues.append(
            QualityIssue(
                code="MULTIVIEW_DURATION_MISMATCH",
                severity=IssueSeverity.ERROR,
                message="video views have inconsistent durations",
                recommendation="Re-synchronize or trim views using capture timestamps.",
                evidence=[
                    Evidence(
                        metric="duration_delta_seconds",
                        value=duration_delta,
                        threshold=rules.multiview.max_duration_delta_seconds,
                    )
                ],
            )
        )
    if fps_delta is not None and fps_delta > rules.multiview.max_fps_delta:
        issues.append(
            QualityIssue(
                code="MULTIVIEW_FPS_MISMATCH",
                severity=IssueSeverity.ERROR,
                message="video views have inconsistent frame rates",
                recommendation="Normalize frame rates using timestamps, not frame index alone.",
                evidence=[
                    Evidence(
                        metric="fps_delta",
                        value=fps_delta,
                        threshold=rules.multiview.max_fps_delta,
                    )
                ],
            )
        )
    if rules.multiview.require_same_resolution and len(resolutions) > 1:
        issues.append(
            QualityIssue(
                code="MULTIVIEW_RESOLUTION_MISMATCH",
                severity=IssueSeverity.ERROR,
                message="video views have inconsistent resolutions",
                recommendation="Normalize resolution only if the target model requires it.",
                evidence=[
                    Evidence(
                        metric="unique_resolutions",
                        value=str(sorted(resolutions)),
                        threshold="one resolution",
                    )
                ],
            )
        )
    checks.append(
        RuleCheck(
            rule_id="multiview.consistency",
            status=CheckStatus.FAIL if issues else CheckStatus.PASS,
            metrics={
                "video_stream_count": len(media),
                "duration_delta_seconds": duration_delta,
                "fps_delta": fps_delta,
                "unique_resolution_count": len(resolutions),
            },
        )
    )
    return checks, issues


class QualityEngine:
    def __init__(self, rules: QualityRuleSet) -> None:
        self.rules = rules

    def assess(
        self,
        episode: CanonicalEpisode,
        *,
        source_manifest_uri: str,
        evidence_dir: Path,
    ) -> QualityReport:
        before = episode.capability.level
        checks: list[RuleCheck] = []
        issues = _structural_issues(episode)
        media_metrics = []
        for stream in episode.streams:
            if stream.modality in {Modality.RGB_VIDEO, Modality.DEPTH_VIDEO}:
                analysis = analyze_media(stream, self.rules.media, evidence_dir)
                media_metrics.append(analysis.metrics)
                checks.extend(analysis.checks)
                issues.extend(analysis.issues)

        multiview_checks, multiview_issues = _multiview_checks(media_metrics, self.rules)
        checks.extend(multiview_checks)
        issues.extend(multiview_issues)

        signal_metrics, signal_checks, signal_issues = analyze_signals(
            episode.streams,
            episode.frame_count,
            self.rules.signals,
        )
        checks.extend(signal_checks)
        issues.extend(signal_issues)
        if not media_metrics and not signal_metrics:
            issues.append(
                QualityIssue(
                    code="QUALITY_NO_CHECKABLE_STREAMS",
                    severity=IssueSeverity.BLOCKER,
                    message="Episode has no supported media or Parquet signal stream to assess",
                    recommendation=(
                        "Add a quality analyzer for this storage type or correct "
                        "the Profile mapping."
                    ),
                    evidence=[
                        Evidence(
                            metric="checkable_stream_count",
                            value=0,
                            threshold="> 0",
                        )
                    ],
                )
            )
            checks.append(
                RuleCheck(
                    rule_id="quality.checkable_streams",
                    status=CheckStatus.FAIL,
                    metrics={"checkable_stream_count": 0},
                )
            )

        blocking = [
            issue
            for issue in issues
            if issue.severity in {IssueSeverity.ERROR, IssueSeverity.BLOCKER}
        ]
        warnings = [issue for issue in issues if issue.severity == IssueSeverity.WARNING]
        if blocking:
            status = QualityStatus.BLOCKED
            after = CapabilityLevel.C0_REGISTERED
        elif warnings:
            status = QualityStatus.WARNING
            after = CapabilityLevel.C1_QUALITY_CHECKED
        else:
            status = QualityStatus.PASS
            after = CapabilityLevel.C1_QUALITY_CHECKED

        return QualityReport(
            episode_id=episode.episode_id,
            source_manifest_uri=source_manifest_uri,
            rule_set_id=self.rules.rule_set_id,
            rule_set_version=self.rules.version,
            status=status,
            capability_before=before,
            capability_after=after,
            checks=checks,
            issues=issues,
            media=media_metrics,
            signals=signal_metrics,
        )

    @staticmethod
    def apply_gate(episode: CanonicalEpisode, report: QualityReport, report_uri: str) -> None:
        episode.schema_version = "1.0.0"
        episode.capability.level = report.capability_after
        if report.status == QualityStatus.BLOCKED:
            episode.capability.gates["quality_checked"] = GateStatus.BLOCKED
            episode.capability.missing_for_next_level = [
                "resolve blocking findings in the quality report"
            ]
        else:
            episode.capability.gates["quality_checked"] = GateStatus.PASS
            episode.capability.missing_for_next_level = [
                "semantic pre-annotation and human review have not been completed"
            ]
        episode.artifacts["quality_report"] = report_uri
