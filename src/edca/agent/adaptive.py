"""Policy-guarded adaptive evidence planning, execution and deterministic fusion."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from edca.agent.config import AgentConfig
from edca.agent.evidence import get_motion_peaks, sample_frames, sample_window
from edca.agent.models import (
    ConflictReport,
    EpisodeInspection,
    EvidenceAssessment,
    EvidenceBundle,
    EvidenceRequest,
    EvidenceRiskReport,
    EvidenceToolCall,
    EvidenceToolName,
    ReanalysisFeedback,
    SemanticAnnotation,
    TimeInterval,
    TraceStatus,
    VerificationDecision,
    ViewAssessment,
    ViewVerificationResult,
)
from edca.domain import CanonicalEpisode
from edca.errors import AgentError


def _clamp_interval(
    interval: TimeInterval,
    duration: float,
    max_window: float,
) -> TimeInterval:
    start = min(max(interval.start_seconds, 0.0), max(duration - 0.01, 0.0))
    end = min(max(interval.end_seconds, start + 0.01), duration)
    if end - start > max_window:
        center = (start + end) / 2
        start = max(center - max_window / 2, 0.0)
        end = min(start + max_window, duration)
    return TimeInterval(start_seconds=start, end_seconds=max(end, start + 0.01))


def detect_evidence_risk(
    annotation: SemanticAnnotation,
    assessment: EvidenceAssessment,
    inspection: EpisodeInspection,
    config: AgentConfig,
    *,
    evidence_round: int,
    feedback: ReanalysisFeedback | None = None,
) -> EvidenceRiskReport:
    """Combine model uncertainty with deterministic risk rules and hard budgets."""

    known_views = set(inspection.video_views)
    reasons = list(assessment.uncertainty_reasons)
    targets = [view for view in assessment.suspicious_views if view in known_views]
    intervals = list(assessment.suspicious_intervals)

    assessments = {item.stream_name: item for item in annotation.view_assessments}
    missing = sorted(known_views - set(assessments))
    if missing:
        reasons.append("MISSING_VIEW_ASSESSMENT")
        targets.extend(missing)

    outcomes = [item.outcome for item in annotation.view_assessments]
    if len(set(outcomes)) > 1:
        reasons.append("CROSS_VIEW_OUTCOME_CONFLICT")
        majority = Counter(outcomes).most_common(1)[0][0]
        targets.extend(
            item.stream_name
            for item in annotation.view_assessments
            if item.outcome != majority
        )

    low_views = [
        item.stream_name
        for item in annotation.view_assessments
        if item.confidence < config.adaptive_evidence.trigger_confidence
    ]
    if low_views:
        reasons.append("LOW_VIEW_CONFIDENCE")
        targets.extend(low_views)
    if annotation.overall_confidence < config.adaptive_evidence.trigger_confidence:
        reasons.append("LOW_GLOBAL_CONFIDENCE")
    low_segments = [
        TimeInterval(
            start_seconds=segment.start_seconds,
            end_seconds=segment.end_seconds,
        )
        for segment in annotation.segments
        if segment.confidence < config.adaptive_evidence.trigger_confidence
    ]
    if low_segments:
        reasons.append("LOW_SEGMENT_CONFIDENCE")
        intervals.extend(low_segments)
        for segment in annotation.segments:
            if segment.confidence < config.adaptive_evidence.trigger_confidence:
                targets.extend(segment.evidence_views)
    if not assessment.sufficient:
        reasons.append("MODEL_REQUESTED_MORE_EVIDENCE")

    if feedback is not None:
        reasons.append("HUMAN_REANALYSIS_REQUEST")
        targets = [view for view in feedback.target_views if view in known_views] or targets
        if feedback.interval is not None:
            intervals = [feedback.interval]

    targets = list(dict.fromkeys(targets))
    if not targets and reasons:
        targets = inspection.video_views[: config.adaptive_evidence.max_verification_views]
    targets = targets[: config.adaptive_evidence.max_verification_views]
    intervals = [
        _clamp_interval(
            item,
            inspection.duration_seconds,
            config.adaptive_evidence.dense_window_seconds,
        )
        for item in intervals[: config.adaptive_evidence.max_verification_views]
    ]

    planned: list[EvidenceRequest] = []
    for request in assessment.requested_evidence:
        if request.view_name not in targets or request.view_name not in known_views:
            continue
        if request.tool == EvidenceToolName.SAMPLE_WINDOW and request.interval is None:
            continue
        if request.tool == EvidenceToolName.SAMPLE_FRAMES and not request.timestamps_seconds:
            continue
        interval = (
            _clamp_interval(
                request.interval,
                inspection.duration_seconds,
                config.adaptive_evidence.dense_window_seconds,
            )
            if request.interval is not None
            else None
        )
        timestamps = [
            min(max(value, 0.0), max(inspection.duration_seconds - 0.001, 0.0))
            for value in request.timestamps_seconds[
                : config.adaptive_evidence.max_added_frames_per_episode
            ]
        ]
        planned.append(
            request.model_copy(
                update={
                    "interval": interval,
                    "timestamps_seconds": timestamps,
                    "top_k": min(
                        request.top_k,
                        config.adaptive_evidence.motion_peak_count,
                    ),
                }
            )
        )
        if len(planned) >= config.adaptive_evidence.max_tool_calls_per_round:
            break
    planned_views = {item.view_name for item in planned}
    for index, view in enumerate(targets):
        if view in planned_views:
            continue
        interval = intervals[min(index, len(intervals) - 1)] if intervals else None
        planned.append(
            EvidenceRequest(
                tool=(
                    EvidenceToolName.SAMPLE_WINDOW
                    if interval is not None
                    else EvidenceToolName.GET_MOTION_PEAKS
                ),
                view_name=view,
                interval=interval,
                top_k=config.adaptive_evidence.motion_peak_count,
                reason="; ".join(dict.fromkeys(reasons)) or "targeted verification",
            )
        )
        if len(planned) >= config.adaptive_evidence.max_tool_calls_per_round:
            break

    needs = bool(reasons) and bool(targets)
    if not config.adaptive_evidence.enabled:
        needs = False
        reasons.append("ADAPTIVE_EVIDENCE_DISABLED")
        planned = []
    if evidence_round > config.adaptive_evidence.max_evidence_rounds:
        needs = False
        reasons.append("EVIDENCE_ROUND_BUDGET_EXHAUSTED")
        planned = []
    return EvidenceRiskReport(
        needs_verification=needs,
        reason_codes=list(dict.fromkeys(reasons)),
        target_views=targets,
        target_intervals=intervals,
        planned_requests=planned,
        evidence_round=evidence_round,
    )


def _request_digest(request: EvidenceRequest, evidence_round: int) -> str:
    payload = request.model_dump(mode="json") | {"round": evidence_round}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def execute_evidence_plan(
    episode: CanonicalEpisode,
    report: EvidenceRiskReport,
    output: Path,
    config: AgentConfig,
    *,
    existing_frame_count: int,
) -> tuple[list[EvidenceBundle], list[EvidenceToolCall]]:
    """Execute only allow-listed, read-only video tools under a frame budget."""

    bundles: list[EvidenceBundle] = []
    records: list[EvidenceToolCall] = []
    remaining = max(config.adaptive_evidence.max_added_frames_per_episode - existing_frame_count, 0)
    for request in report.planned_requests[: config.adaptive_evidence.max_tool_calls_per_round]:
        call_id = f"{request.tool.value}__{_request_digest(request, report.evidence_round)}"
        started = time.perf_counter()
        record = EvidenceToolCall(
            call_id=call_id,
            tool=request.tool,
            view_name=request.view_name,
            arguments=request.model_dump(mode="json"),
            status=TraceStatus.SUCCEEDED,
            evidence_round=report.evidence_round,
            duration_ms=0,
        )
        try:
            manifest_path = (
                output / f"evidence_manifest_r{report.evidence_round}_{call_id}.json"
            )
            if manifest_path.is_file():
                bundle = EvidenceBundle.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
                record.cache_hit = True
                record.evidence_manifest_uri = str(manifest_path.resolve())
                remaining -= len(bundle.frames)
                bundles.append(bundle)
                record.duration_ms = int((time.perf_counter() - started) * 1000)
                records.append(record)
                continue
            if remaining <= 0:
                raise AgentError("adaptive evidence frame budget exhausted")
            if request.tool == EvidenceToolName.SAMPLE_FRAMES:
                timestamps = request.timestamps_seconds[:remaining]
                bundle = sample_frames(
                    episode,
                    view_name=request.view_name,
                    timestamps_seconds=timestamps,
                    output=output,
                    config=config.sampling,
                    evidence_round=report.evidence_round,
                    request_id=call_id,
                )
            elif request.tool == EvidenceToolName.SAMPLE_WINDOW:
                if request.interval is None:
                    raise AgentError("sample_window requires an interval")
                max_count = max(
                    int(
                        (request.interval.end_seconds - request.interval.start_seconds)
                        * config.adaptive_evidence.dense_sample_fps
                    )
                    + 1,
                    2,
                )
                effective_fps = min(
                    config.adaptive_evidence.dense_sample_fps,
                    remaining
                    / max(
                        request.interval.end_seconds - request.interval.start_seconds,
                        0.01,
                    ),
                )
                if max_count > remaining:
                    effective_fps = max(
                        (remaining - 1)
                        / max(
                            request.interval.end_seconds - request.interval.start_seconds,
                            0.01,
                        ),
                        0.1,
                    )
                bundle = sample_window(
                    episode,
                    view_name=request.view_name,
                    start_seconds=request.interval.start_seconds,
                    end_seconds=request.interval.end_seconds,
                    fps=effective_fps,
                    output=output,
                    config=config.sampling,
                    evidence_round=report.evidence_round,
                    request_id=call_id,
                )
            elif request.tool == EvidenceToolName.GET_MOTION_PEAKS:
                peaks = get_motion_peaks(
                    episode,
                    view_name=request.view_name,
                    top_k=min(request.top_k, remaining),
                )
                if not peaks:
                    raise AgentError("motion peak detector returned no candidate frames")
                bundle = sample_frames(
                    episode,
                    view_name=request.view_name,
                    timestamps_seconds=[timestamp for timestamp, _ in peaks],
                    output=output,
                    config=config.sampling,
                    evidence_round=report.evidence_round,
                    request_id=call_id,
                )
            else:  # pragma: no cover - guarded by the enum
                raise AgentError(f"unsupported evidence tool '{request.tool}'")
            remaining -= len(bundle.frames)
            record.evidence_manifest_uri = bundle.manifest_uri
            bundles.append(bundle)
        except (AgentError, OSError, ValueError) as exc:
            record.status = TraceStatus.FAILED
            record.error = str(exc)
        record.duration_ms = int((time.perf_counter() - started) * 1000)
        records.append(record)
    return bundles, records


def evidence_for_view(
    view_name: str,
    coarse: EvidenceBundle,
    adaptive: list[EvidenceBundle],
) -> EvidenceBundle:
    frames = [item for item in coarse.frames if item.stream_name == view_name]
    sheets: dict[str, str] = {}
    if view_name in coarse.contact_sheets:
        sheets[f"{view_name}.coarse"] = coarse.contact_sheets[view_name]
    for index, bundle in enumerate(adaptive):
        frames.extend(item for item in bundle.frames if item.stream_name == view_name)
        if view_name in bundle.contact_sheets:
            sheets[f"{view_name}.adaptive_{index}"] = bundle.contact_sheets[view_name]
    return EvidenceBundle(
        episode_id=coarse.episode_id,
        sampling_strategy="coarse_plus_adaptive_targeted",
        frames=frames,
        contact_sheets=sheets,
        evidence_round=max((item.evidence_round for item in adaptive), default=0),
    )


def resolve_view_verifications(
    proposal: SemanticAnnotation,
    results: list[ViewVerificationResult],
    config: AgentConfig,
) -> tuple[SemanticAnnotation, ConflictReport]:
    """Fuse verifier outputs without another model call."""

    resolved = proposal.model_copy(deep=True)
    reason_codes: list[str] = []
    applied: list[str] = []
    unresolved: list[str] = []
    assessment_by_view = {item.stream_name: item for item in resolved.view_assessments}

    accepted = [
        item
        for item in results
        if item.decision == VerificationDecision.CORRECT
        and item.correction is not None
        and item.confidence >= config.adaptive_evidence.verifier_apply_threshold
    ]
    for item in results:
        if item.decision == VerificationDecision.UNCERTAIN:
            unresolved.append(item.view_name)
            reason_codes.append("VIEW_VERIFIER_UNCERTAIN")
            continue
        if item.decision == VerificationDecision.CORRECT and item not in accepted:
            unresolved.append(item.view_name)
            reason_codes.append("CORRECTION_BELOW_APPLY_THRESHOLD")
            continue
        if item in accepted and item.correction is not None and item.correction.outcome is not None:
            assessment_by_view[item.view_name] = ViewAssessment(
                stream_name=item.view_name,
                outcome=item.correction.outcome,
                summary=item.summary,
                confidence=item.confidence,
            )
            applied.append(f"{item.view_name}.outcome")

    resolved.view_assessments = list(assessment_by_view.values())
    outcome_counts = Counter(item.outcome for item in resolved.view_assessments)
    if outcome_counts:
        ranked = outcome_counts.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            resolved.outcome = ranked[0][0]
        else:
            resolved.outcome = type(resolved.outcome).UNCERTAIN
            unresolved.extend(item.view_name for item in results)
            reason_codes.append("OUTCOME_TIE_AFTER_VERIFICATION")

    corrections = [item.correction for item in accepted if item.correction is not None]
    for field in ("task_description", "objects", "segments"):
        values = [getattr(item, field) for item in corrections if getattr(item, field) is not None]
        if values and all(value == values[0] for value in values):
            setattr(resolved, field, values[0])
            applied.append(field)
        elif len(values) > 1:
            reason_codes.append(f"CONFLICTING_{field.upper()}_CORRECTIONS")
            unresolved.extend(item.view_name for item in accepted)

    unresolved = list(dict.fromkeys(unresolved))
    report = ConflictReport(
        resolved=not unresolved,
        evidence_round=max((item.evidence_round for item in results), default=0),
        reason_codes=list(dict.fromkeys(reason_codes)),
        verified_views=[item.view_name for item in results],
        applied_corrections=applied,
        unresolved_views=unresolved,
    )
    return resolved, report
