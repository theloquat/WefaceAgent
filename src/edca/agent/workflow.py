"""Explicit state machine: deterministic gates around optional model reasoning."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from edca.agent.config import AgentConfig
from edca.agent.evidence import refine_phase_boundaries, sample_evidence
from edca.agent.models import (
    AgentRoute,
    AgentRun,
    AgentRunStatus,
    AgentTraceStep,
    TraceStatus,
)
from edca.agent.tools import (
    create_review_task,
    inspect_episode,
    load_quality_report,
    require_c1,
    validate_annotation,
    write_json,
)
from edca.agent.vlm import VisionLanguageModel, VlmRequest, invoke_semantic_model
from edca.domain import CanonicalEpisode
from edca.errors import AgentError
from edca.quality import QualityStatus

Checkpoint = Callable[[AgentRun], None]


def _record(
    run: AgentRun,
    *,
    state: AgentRunStatus,
    decision: str,
    tool: str,
    status: TraceStatus,
    started: float,
    input_summary: dict[str, Any] | None = None,
    output_summary: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    duration_ms = max(int((time.perf_counter() - started) * 1000), 0)
    run.status = state
    run.updated_at = datetime.now(UTC)
    run.trace.append(
        AgentTraceStep(
            sequence=len(run.trace),
            state=state,
            decision=decision,
            tool=tool,
            status=status,
            started_at=run.updated_at - timedelta(milliseconds=duration_ms),
            duration_ms=duration_ms,
            input_summary=input_summary or {},
            output_summary=output_summary or {},
            error=error,
        )
    )


def _route(task_instruction: str | None, view_count: int) -> AgentRoute:
    if not task_instruction:
        return AgentRoute.TASK_RECOVERY
    if view_count > 1:
        return AgentRoute.MULTI_VIEW
    return AgentRoute.SINGLE_VIEW


class SemanticCurationAgent:
    def __init__(
        self,
        config: AgentConfig,
        model: VisionLanguageModel,
    ) -> None:
        self.config = config
        self.model = model

    def run(
        self,
        episode: CanonicalEpisode,
        *,
        source_manifest_uri: str,
        output: Path,
        checkpoint: Checkpoint | None = None,
    ) -> AgentRun:
        run = AgentRun(
            run_id=f"run__{episode.episode_id}__{uuid.uuid4().hex[:10]}",
            episode_id=episode.episode_id,
            agent_id=self.config.agent_id,
            agent_version=self.config.version,
            status=AgentRunStatus.RECEIVED,
            source_manifest_uri=source_manifest_uri,
        )

        def save() -> None:
            if checkpoint:
                checkpoint(run)

        save()
        started = time.perf_counter()
        inspection = inspect_episode(episode)
        _record(
            run,
            state=AgentRunStatus.VALIDATING,
            decision="inspect modalities, task and capability before selecting tools",
            tool="inspect_episode",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary=inspection.model_dump(mode="json"),
        )
        save()

        started = time.perf_counter()
        try:
            require_c1(episode)
            if episode.quality is None:
                raise AgentError("Episode has no quality assessment reference")
            report = load_quality_report(Path(episode.quality.report_uri))
            run.quality_report_uri = episode.quality.report_uri
            if report.status == QualityStatus.BLOCKED:
                raise AgentError("quality report is blocked")
        except AgentError as exc:
            run.route = AgentRoute.QC_BLOCKED
            _record(
                run,
                state=AgentRunStatus.QC_BLOCKED,
                decision="stop before model inference because the mandatory C1 gate failed",
                tool="get_quality_report",
                status=TraceStatus.FAILED,
                started=started,
                error=str(exc),
            )
            save()
            return run
        _record(
            run,
            state=AgentRunStatus.VALIDATING,
            decision="mandatory quality gate passed; semantic tools may run",
            tool="get_quality_report",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "quality_status": report.status.value,
                "issue_count": len(report.issues),
            },
        )
        save()

        run.route = _route(inspection.task_instruction, len(inspection.video_views))
        started = time.perf_counter()
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "select task-recovery, single-view or multi-view semantic path "
                "from explicit Episode context"
            ),
            tool="route_episode",
            status=TraceStatus.SUCCEEDED,
            started=started,
            input_summary={
                "has_task": bool(inspection.task_instruction),
                "video_view_count": len(inspection.video_views),
            },
            output_summary={"route": run.route.value},
        )
        save()

        started = time.perf_counter()
        try:
            evidence = sample_evidence(
                episode,
                output / "evidence",
                self.config.sampling,
            )
        except AgentError as exc:
            _record(
                run,
                state=AgentRunStatus.FAILED,
                decision="evidence is required before any VLM call",
                tool="sample_evidence",
                status=TraceStatus.FAILED,
                started=started,
                error=str(exc),
            )
            save()
            return run
        run.evidence = evidence
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision="uniformly sample each available view before coarse semantic inference",
            tool="sample_evidence",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "frame_count": len(evidence.frames),
                "contact_sheets": list(evidence.contact_sheets),
            },
        )
        save()

        started = time.perf_counter()
        request = VlmRequest(
            episode_id=episode.episode_id,
            prompt_version=self.config.prompt_version,
            source_task=inspection.task_instruction,
            inspection=inspection,
            evidence=evidence,
        )
        raw_response_path = output / "model" / "responses.json"
        call = invoke_semantic_model(
            self.model,
            request,
            max_attempts=self.config.max_model_attempts,
            raw_response_path=raw_response_path,
            annotation_validator=lambda annotation: (
                validate_annotation(
                    annotation,
                    inspection,
                    self.config,
                ).errors
            ),
        )
        run.model_invocation = call.invocation
        run.proposal = call.annotation
        model_failed = call.annotation is None or call.error is not None
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision="request schema-constrained semantic proposal; retry invalid output once",
            tool="propose_task_semantics",
            status=TraceStatus.FAILED if model_failed else TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "attempt_count": call.invocation.attempt_count,
                "has_proposal": call.annotation is not None,
            },
            error=call.error,
        )
        save()

        proposal_path: Path | None = None
        if run.proposal is not None:
            started = time.perf_counter()
            run.proposal, run.refinements = refine_phase_boundaries(
                episode,
                run.proposal,
                self.config.sampling,
            )
            _record(
                run,
                state=AgentRunStatus.CURATING,
                decision=(
                    "check candidate internal boundaries against local motion peaks; "
                    "apply only salient, order-preserving changes"
                ),
                tool="refine_phase_boundaries",
                status=TraceStatus.SUCCEEDED,
                started=started,
                output_summary={
                    "candidate_count": len(run.refinements),
                    "applied_count": sum(item.applied for item in run.refinements),
                },
            )
            save()

            started = time.perf_counter()
            run.validation = validate_annotation(
                run.proposal,
                inspection,
                self.config,
            )
            proposal_path = output / "preannotation.json"
            write_json(proposal_path, run.proposal.model_dump(mode="json"))
            _record(
                run,
                state=AgentRunStatus.CURATING,
                decision=(
                    "combine schema, time bounds, known views, quality and "
                    "cross-view agreement instead of trusting model confidence alone"
                ),
                tool="validate_annotation",
                status=(TraceStatus.SUCCEEDED if run.validation.valid else TraceStatus.FAILED),
                started=started,
                output_summary=run.validation.model_dump(mode="json"),
                error="; ".join(run.validation.errors) or None,
            )
            save()

        needs_review = (
            self.config.require_human_confirmation
            or model_failed
            or run.validation is None
            or not run.validation.valid
            or run.validation.composite_confidence < self.config.confidence.review_threshold
            or run.validation.view_consistency_score < 1
            or not episode.task.instruction
        )
        if not needs_review:
            started = time.perf_counter()
            _record(
                run,
                state=AgentRunStatus.PREANNOTATED,
                decision=(
                    "proposal passed deterministic guards; retain it as pre-annotation "
                    "without granting C2 or ground-truth status"
                ),
                tool="finalize_preannotation",
                status=TraceStatus.SUCCEEDED,
                started=started,
            )
            save()
            return run

        started = time.perf_counter()
        run.review_task = create_review_task(
            episode,
            run.validation,
            run_id=run.run_id,
            proposal_uri=str(proposal_path.resolve()) if proposal_path else None,
            evidence_manifest_uri=evidence.manifest_uri,
            review_threshold=self.config.confidence.review_threshold,
            model_failed=model_failed,
        )
        _record(
            run,
            state=AgentRunStatus.AWAITING_REVIEW,
            decision=(
                "preserve the VLM result as a proposal and require human confirmation "
                "before C2 or ground-truth status"
            ),
            tool="create_review_task",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "priority": run.review_task.priority.value,
                "reason_codes": [reason.code for reason in run.review_task.reasons],
            },
        )
        save()
        return run
