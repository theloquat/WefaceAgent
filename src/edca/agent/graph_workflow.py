"""LangGraph orchestration for the v1.2 evidence-adaptive curation Agent."""

from __future__ import annotations

import hashlib
import json
import operator
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import ValidationError

from edca.agent.adaptive import (
    detect_evidence_risk,
    evidence_for_view,
    execute_evidence_plan,
    resolve_view_verifications,
)
from edca.agent.config import AgentConfig
from edca.agent.evidence import refine_phase_boundaries, sample_evidence
from edca.agent.models import (
    AgentRoute,
    AgentRun,
    AgentRunStatus,
    ConflictReport,
    EpisodeInspection,
    EvidenceAssessment,
    EvidenceRiskReport,
    ModelInvocation,
    ReanalysisFeedback,
    ReviewReason,
    TraceStatus,
    VerificationDecision,
    ViewVerificationResult,
)
from edca.agent.tools import (
    create_review_task,
    inspect_episode,
    load_quality_report,
    require_c1,
    validate_annotation,
    write_json,
)
from edca.agent.vlm import (
    ViewVerificationRequest,
    VisionLanguageModel,
    VlmRequest,
    parse_proposal_response,
    parse_verification_response,
)
from edca.agent.workflow import _record
from edca.domain import CanonicalEpisode
from edca.errors import AgentError
from edca.quality import QualityStatus


class CurationGraphState(TypedDict, total=False):
    episode: dict[str, Any]
    source_manifest_uri: str
    output_uri: str
    run: dict[str, Any]
    inspection: dict[str, Any]
    route_instructions: str
    model_attempts: int
    model_error: str | None
    raw_responses: list[str]
    risk_report: dict[str, Any]
    verification_tasks: list[dict[str, Any]]
    verification_task: dict[str, Any]
    verification_results: Annotated[list[dict[str, Any]], operator.add]
    verification_invocations: Annotated[list[dict[str, Any]], operator.add]
    verification_errors: Annotated[list[dict[str, Any]], operator.add]
    review_decision: dict[str, Any]
    reanalysis_feedback: dict[str, Any]


_ROUTE_INSTRUCTIONS = {
    AgentRoute.SINGLE_VIEW: (
        "Use the single available view. Do not claim cross-view agreement and mark "
        "occluded or ambiguous events as uncertain."
    ),
    AgentRoute.MULTI_VIEW: (
        "Assess every available view, populate one view_assessment per view, and expose "
        "rather than hide disagreements between views."
    ),
    AgentRoute.TASK_RECOVERY: (
        "The source task is missing. Infer only a candidate task from visual evidence, "
        "prefer outcome=uncertain when ambiguous, and require human confirmation."
    ),
}


def _route(inspection: EpisodeInspection) -> AgentRoute:
    if not inspection.task_instruction:
        return AgentRoute.TASK_RECOVERY
    if len(inspection.video_views) > 1:
        return AgentRoute.MULTI_VIEW
    return AgentRoute.SINGLE_VIEW


def _as_run(value: AgentRun | dict[str, Any]) -> AgentRun:
    return value if isinstance(value, AgentRun) else AgentRun.model_validate(value)


def _as_episode(value: CanonicalEpisode | dict[str, Any]) -> CanonicalEpisode:
    return value if isinstance(value, CanonicalEpisode) else CanonicalEpisode.model_validate(value)


def _as_inspection(value: EpisodeInspection | dict[str, Any]) -> EpisodeInspection:
    return (
        value
        if isinstance(value, EpisodeInspection)
        else EpisodeInspection.model_validate(value)
    )


def _run_payload(run: AgentRun) -> dict[str, Any]:
    return run.model_dump(mode="json")


class LangGraphSemanticCurationAgent:
    """Explicit graph with bounded evidence acquisition and human feedback recovery."""

    engine_id = "langgraph"

    def __init__(self, config: AgentConfig, model: VisionLanguageModel) -> None:
        self.config = config
        self.model = model

    def build(self, checkpointer: BaseCheckpointSaver[Any]) -> Any:
        builder = StateGraph(CurationGraphState)
        builder.add_node("inspect_episode", self._inspect_episode)
        builder.add_node("quality_gate", self._quality_gate)
        builder.add_node("route_episode", self._route_episode)
        builder.add_node("single_view_path", self._single_view_path)
        builder.add_node("multi_view_path", self._multi_view_path)
        builder.add_node("task_recovery_path", self._task_recovery_path)
        builder.add_node("sample_evidence", self._sample_evidence)
        builder.add_node("propose_semantics", self._propose_semantics)
        builder.add_node("detect_evidence_risk", self._detect_evidence_risk)
        builder.add_node("execute_evidence_tools", self._execute_evidence_tools)
        builder.add_node("verify_view", self._verify_view)
        builder.add_node("resolve_view_claims", self._resolve_view_claims)
        builder.add_node("refine_boundaries", self._refine_boundaries)
        builder.add_node("validate_annotation", self._validate_annotation)
        builder.add_node("create_review_task", self._create_review_task)
        builder.add_node("finalize_preannotation", self._finalize_preannotation)
        builder.add_node("human_review", self._human_review)
        builder.add_node("prepare_reanalysis", self._prepare_reanalysis)
        builder.add_node("finalize_human_review", self._finalize_human_review)

        builder.add_edge(START, "inspect_episode")
        builder.add_edge("inspect_episode", "quality_gate")
        builder.add_conditional_edges(
            "quality_gate",
            self._after_quality,
            {"blocked": END, "continue": "route_episode"},
        )
        builder.add_conditional_edges(
            "route_episode",
            self._after_route,
            {
                AgentRoute.SINGLE_VIEW.value: "single_view_path",
                AgentRoute.MULTI_VIEW.value: "multi_view_path",
                AgentRoute.TASK_RECOVERY.value: "task_recovery_path",
            },
        )
        builder.add_edge("single_view_path", "sample_evidence")
        builder.add_edge("multi_view_path", "sample_evidence")
        builder.add_edge("task_recovery_path", "sample_evidence")
        builder.add_conditional_edges(
            "sample_evidence",
            self._after_evidence,
            {"failed": END, "continue": "propose_semantics"},
        )
        builder.add_conditional_edges(
            "propose_semantics",
            self._after_model,
            {
                "retry": "propose_semantics",
                "proposal": "detect_evidence_risk",
                "exhausted": "create_review_task",
            },
        )
        builder.add_conditional_edges(
            "detect_evidence_risk",
            self._after_risk,
            {"adaptive": "execute_evidence_tools", "direct": "refine_boundaries"},
        )
        builder.add_conditional_edges(
            "execute_evidence_tools",
            self._dispatch_verifications,
        )
        builder.add_edge("verify_view", "resolve_view_claims")
        builder.add_edge("resolve_view_claims", "refine_boundaries")
        builder.add_edge("refine_boundaries", "validate_annotation")
        builder.add_conditional_edges(
            "validate_annotation",
            self._after_validation,
            {"review": "create_review_task", "complete": "finalize_preannotation"},
        )
        builder.add_edge("create_review_task", "human_review")
        builder.add_conditional_edges(
            "human_review",
            self._after_human_review,
            {
                "finalize": "finalize_human_review",
                "reanalyze": "prepare_reanalysis",
            },
        )
        builder.add_conditional_edges(
            "prepare_reanalysis",
            self._after_reanalysis_preparation,
            {"adaptive": "execute_evidence_tools", "exhausted": "create_review_task"},
        )
        builder.add_edge("finalize_human_review", END)
        builder.add_edge("finalize_preannotation", END)
        return builder.compile(checkpointer=checkpointer)

    def run(
        self,
        episode: CanonicalEpisode,
        *,
        source_manifest_uri: str,
        output: Path,
        checkpointer: BaseCheckpointSaver[Any],
        checkpoint_uri: str,
    ) -> AgentRun:
        run = AgentRun(
            run_id=f"run__{episode.episode_id}__{uuid.uuid4().hex[:10]}",
            episode_id=episode.episode_id,
            agent_id=self.config.agent_id,
            agent_version=self.config.version,
            status=AgentRunStatus.RECEIVED,
            source_manifest_uri=source_manifest_uri,
            orchestration_engine=self.engine_id,
            checkpoint_uri=checkpoint_uri,
        )
        run.checkpoint_thread_id = run.run_id
        graph = self.build(checkpointer)
        graph_config = {
            "configurable": {"thread_id": run.run_id},
            "recursion_limit": 64,
        }
        graph.invoke(
            {
                "episode": episode.model_dump(mode="json"),
                "source_manifest_uri": source_manifest_uri,
                "output_uri": str(output.resolve()),
                "run": _run_payload(run),
                "model_attempts": 0,
                "model_error": None,
                "raw_responses": [],
                "verification_results": [],
                "verification_invocations": [],
                "verification_errors": [],
            },
            config=graph_config,
        )
        snapshot = graph.get_state(graph_config)
        return _as_run(snapshot.values["run"])

    def _inspect_episode(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        started = time.perf_counter()
        inspection = inspect_episode(_as_episode(state["episode"]))
        _record(
            run,
            state=AgentRunStatus.VALIDATING,
            decision="inspect modalities, task and capability before selecting graph edges",
            tool="inspect_episode",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary=inspection.model_dump(mode="json"),
        )
        return {"run": _run_payload(run), "inspection": inspection.model_dump(mode="json")}

    def _quality_gate(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        episode = _as_episode(state["episode"])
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
                decision="stop before model inference because the C1 gate failed",
                tool="get_quality_report",
                status=TraceStatus.FAILED,
                started=started,
                error=str(exc),
            )
            return {"run": _run_payload(run)}
        _record(
            run,
            state=AgentRunStatus.VALIDATING,
            decision="mandatory quality gate passed; semantic graph nodes may run",
            tool="get_quality_report",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "quality_status": report.status.value,
                "issue_count": len(report.issues),
            },
        )
        return {"run": _run_payload(run)}

    @staticmethod
    def _after_quality(state: CurationGraphState) -> str:
        return (
            "blocked"
            if _as_run(state["run"]).status == AgentRunStatus.QC_BLOCKED
            else "continue"
        )

    def _route_episode(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        inspection = _as_inspection(state["inspection"])
        started = time.perf_counter()
        run.route = _route(inspection)
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision="choose a route-specific graph edge from explicit Episode context",
            tool="route_episode",
            status=TraceStatus.SUCCEEDED,
            started=started,
            input_summary={
                "has_task": bool(inspection.task_instruction),
                "video_view_count": len(inspection.video_views),
            },
            output_summary={"route": run.route.value},
        )
        return {"run": _run_payload(run)}

    @staticmethod
    def _after_route(state: CurationGraphState) -> str:
        route = _as_run(state["run"]).route
        if route not in _ROUTE_INSTRUCTIONS:
            raise AgentError(f"unsupported semantic route '{route}'")
        return route.value

    def _single_view_path(self, state: CurationGraphState) -> dict[str, Any]:
        del state
        return {"route_instructions": _ROUTE_INSTRUCTIONS[AgentRoute.SINGLE_VIEW]}

    def _multi_view_path(self, state: CurationGraphState) -> dict[str, Any]:
        del state
        return {"route_instructions": _ROUTE_INSTRUCTIONS[AgentRoute.MULTI_VIEW]}

    def _task_recovery_path(self, state: CurationGraphState) -> dict[str, Any]:
        del state
        return {"route_instructions": _ROUTE_INSTRUCTIONS[AgentRoute.TASK_RECOVERY]}

    def _sample_evidence(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        started = time.perf_counter()
        try:
            evidence = sample_evidence(
                _as_episode(state["episode"]),
                Path(state["output_uri"]) / "evidence",
                self.config.sampling,
            )
        except AgentError as exc:
            _record(
                run,
                state=AgentRunStatus.FAILED,
                decision="coarse evidence is required before any model node",
                tool="sample_evidence",
                status=TraceStatus.FAILED,
                started=started,
                error=str(exc),
            )
            return {"run": _run_payload(run)}
        run.evidence = evidence
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision="sample every available view once for the cost-efficient global pass",
            tool="sample_evidence",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "frame_count": len(evidence.frames),
                "contact_sheets": list(evidence.contact_sheets),
            },
        )
        return {"run": _run_payload(run)}

    @staticmethod
    def _after_evidence(state: CurationGraphState) -> str:
        return "failed" if _as_run(state["run"]).status == AgentRunStatus.FAILED else "continue"

    def _propose_semantics(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        inspection = _as_inspection(state["inspection"])
        if run.evidence is None or run.route is None:
            raise AgentError("graph invariant failed: route and coarse evidence are required")
        attempts = state.get("model_attempts", 0) + 1
        raw_responses = list(state.get("raw_responses", []))
        prior_error = state.get("model_error")
        request = VlmRequest(
            episode_id=run.episode_id,
            prompt_version=self.config.prompt_version,
            source_task=inspection.task_instruction,
            inspection=inspection,
            evidence=run.evidence,
            route=run.route.value,
            route_instructions=state["route_instructions"],
            correction=prior_error,
        )
        started = time.perf_counter()
        envelope = None
        error: str | None = None
        raw = ""
        try:
            raw = self.model.generate(request)
            raw_responses.append(raw)
            candidate = parse_proposal_response(raw)
            validation = validate_annotation(candidate.annotation, inspection, self.config)
            if validation.errors:
                raise ValueError("; ".join(validation.errors))
            envelope = candidate
        except (AgentError, ValueError, ValidationError, json.JSONDecodeError) as exc:
            error = str(exc)

        duration_ms = int((time.perf_counter() - started) * 1000)
        model_dir = Path(state["output_uri"]) / "model"
        raw_response_path = model_dir / f"global_attempt_{attempts}.json"
        write_json(
            raw_response_path,
            {
                "response": raw or None,
                "error": error,
                "provider": self.model.provider,
                "model_id": self.model.model_id,
            },
        )
        aggregate_path = model_dir / "responses_global.json"
        write_json(
            aggregate_path,
            {
                "responses": raw_responses,
                "final_error": error,
                "attempt_count": attempts,
                "provider": self.model.provider,
                "model_id": self.model.model_id,
            },
        )
        digest = hashlib.sha256(raw.encode()).hexdigest() if raw else None
        invocation = ModelInvocation(
            provider=self.model.provider,
            model_id=self.model.model_id,
            prompt_version=self.config.prompt_version,
            attempt_count=1,
            response_sha256=digest,
            raw_response_uri=str(raw_response_path.resolve()),
            request_kind="global_proposal",
            evidence_round=0,
            duration_ms=duration_ms,
        )
        run.model_invocations.append(invocation)
        run.model_invocation = invocation.model_copy(
            update={
                "attempt_count": attempts,
                "raw_response_uri": str(aggregate_path.resolve()),
            }
        )
        run.proposal = envelope.annotation if envelope else None
        run.evidence_assessment = envelope.evidence_assessment if envelope else None
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "request a structured proposal and explicit evidence sufficiency decision; "
                "retry only invalid structured output"
            ),
            tool="propose_task_semantics",
            status=TraceStatus.SUCCEEDED if envelope is not None else TraceStatus.FAILED,
            started=started,
            input_summary={
                "route": run.route.value,
                "attempt": attempts,
                "has_correction": bool(prior_error),
            },
            output_summary={
                "has_proposal": envelope is not None,
                "evidence_sufficient": (
                    envelope.evidence_assessment.sufficient if envelope else None
                ),
            },
            error=error,
        )
        return {
            "run": _run_payload(run),
            "model_attempts": attempts,
            "model_error": error,
            "raw_responses": raw_responses,
        }

    def _after_model(self, state: CurationGraphState) -> str:
        if _as_run(state["run"]).proposal is not None:
            return "proposal"
        if state.get("model_attempts", 0) < self.config.max_model_attempts:
            return "retry"
        return "exhausted"

    def _risk_for(
        self,
        state: CurationGraphState,
        *,
        feedback: ReanalysisFeedback | None,
        evidence_round: int,
    ) -> EvidenceRiskReport:
        run = _as_run(state["run"])
        if run.proposal is None:
            raise AgentError("graph invariant failed: proposal is required for risk detection")
        report = detect_evidence_risk(
            run.proposal,
            run.evidence_assessment or EvidenceAssessment(),
            _as_inspection(state["inspection"]),
            self.config,
            evidence_round=evidence_round,
            feedback=feedback,
        )
        if evidence_round == 1:
            calls_used = sum(item.attempt_count for item in run.model_invocations)
            remaining = max(self.config.adaptive_evidence.max_initial_vlm_calls - calls_used, 0)
            targets = report.target_views[:remaining]
            requests = [item for item in report.planned_requests if item.view_name in targets]
            report = report.model_copy(
                update={
                    "target_views": targets,
                    "planned_requests": requests,
                    "needs_verification": report.needs_verification and bool(targets),
                    "reason_codes": (
                        report.reason_codes
                        + (["INITIAL_MODEL_CALL_BUDGET_EXHAUSTED"] if not targets else [])
                    ),
                }
            )
        return report

    def _detect_evidence_risk(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        started = time.perf_counter()
        report = self._risk_for(state, feedback=None, evidence_round=1)
        run.risk_reports.append(report)
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "combine model uncertainty and deterministic rules before spending "
                "additional video-tool or VLM budget"
            ),
            tool="detect_evidence_risk",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "needs_verification": report.needs_verification,
                "reason_codes": report.reason_codes,
                "target_views": report.target_views,
                "planned_tools": [item.tool.value for item in report.planned_requests],
            },
        )
        return {"run": _run_payload(run), "risk_report": report.model_dump(mode="json")}

    @staticmethod
    def _after_risk(state: CurationGraphState) -> str:
        return (
            "adaptive"
            if EvidenceRiskReport.model_validate(state["risk_report"]).needs_verification
            else "direct"
        )

    def _execute_evidence_tools(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        report = EvidenceRiskReport.model_validate(state["risk_report"])
        started = time.perf_counter()
        bundles, calls = execute_evidence_plan(
            _as_episode(state["episode"]),
            report,
            Path(state["output_uri"]) / "adaptive_evidence",
            self.config,
            existing_frame_count=sum(len(item.frames) for item in run.adaptive_evidence),
        )
        run.adaptive_evidence.extend(bundles)
        run.evidence_tool_calls.extend(calls)
        run.evidence_round = report.evidence_round
        tasks = [
            {
                "target_view": view,
                "evidence_round": report.evidence_round,
                "risk_report": report.model_dump(mode="json"),
            }
            for view in report.target_views
        ]
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "execute only allow-listed read-only video tools under per-round and "
                "per-Episode frame budgets"
            ),
            tool="execute_evidence_plan",
            status=(
                TraceStatus.SUCCEEDED
                if any(item.status == TraceStatus.SUCCEEDED for item in calls)
                else TraceStatus.FAILED
            ),
            started=started,
            output_summary={
                "round": report.evidence_round,
                "tool_call_count": len(calls),
                "added_frame_count": sum(len(item.frames) for item in bundles),
                "verification_views": report.target_views,
            },
            error=(
                "; ".join(item.error for item in calls if item.error)
                if calls and not bundles
                else None
            ),
        )
        return {"run": _run_payload(run), "verification_tasks": tasks}

    def _dispatch_verifications(self, state: CurationGraphState) -> str | list[Send]:
        tasks = state.get("verification_tasks", [])
        if not tasks:
            return "resolve_view_claims"
        packet_base = {
            "episode": state["episode"],
            "inspection": state["inspection"],
            "run": state["run"],
            "output_uri": state["output_uri"],
            "reanalysis_feedback": state.get("reanalysis_feedback", {}),
        }
        return [
            Send("verify_view", packet_base | {"verification_task": task})
            for task in tasks
        ]

    def _verify_view(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        if run.proposal is None or run.evidence is None:
            raise AgentError("graph invariant failed: verifier requires proposal and evidence")
        task = state["verification_task"]
        view = str(task["target_view"])
        evidence_round = int(task["evidence_round"])
        report = EvidenceRiskReport.model_validate(task["risk_report"])
        evidence = evidence_for_view(view, run.evidence, run.adaptive_evidence)
        feedback_payload = state.get("reanalysis_feedback")
        feedback = (
            ReanalysisFeedback.model_validate(feedback_payload)
            if feedback_payload
            else None
        )
        request = ViewVerificationRequest(
            episode_id=run.episode_id,
            prompt_version=self.config.prompt_version,
            source_task=_as_inspection(state["inspection"]).task_instruction,
            inspection=_as_inspection(state["inspection"]),
            target_view=view,
            evidence=evidence,
            prior_annotation=run.proposal,
            risk_report=report,
            evidence_round=evidence_round,
            feedback=feedback,
        )
        started = time.perf_counter()
        raw = ""
        error: str | None = None
        result: ViewVerificationResult
        try:
            raw = self.model.generate(request)
            result = parse_verification_response(raw)
            result.evidence_round = evidence_round
            if result.view_name != view:
                raise ValueError(
                    f"verifier returned view '{result.view_name}' for target '{view}'"
                )
            duration = _as_inspection(state["inspection"]).duration_seconds
            if any(item.end_seconds > duration + 0.05 for item in result.supporting_intervals):
                raise ValueError("verifier interval exceeds Episode duration")
        except (AgentError, ValueError, ValidationError, json.JSONDecodeError) as exc:
            error = str(exc)
            result = ViewVerificationResult(
                view_name=view,
                evidence_round=evidence_round,
                decision=VerificationDecision.UNCERTAIN,
                summary=f"Verifier failed safely: {error}",
                confidence=0,
            )
        duration_ms = int((time.perf_counter() - started) * 1000)
        raw_path = (
            Path(state["output_uri"])
            / "model"
            / f"verification_r{evidence_round}_{view.replace('/', '_').replace('.', '_')}.json"
        )
        write_json(
            raw_path,
            {
                "response": raw or None,
                "parsed": result.model_dump(mode="json"),
                "error": error,
                "provider": self.model.provider,
                "model_id": self.model.model_id,
            },
        )
        invocation = ModelInvocation(
            provider=self.model.provider,
            model_id=self.model.model_id,
            prompt_version=self.config.prompt_version,
            attempt_count=1,
            response_sha256=hashlib.sha256(raw.encode()).hexdigest() if raw else None,
            raw_response_uri=str(raw_path.resolve()),
            request_kind="view_verification",
            target_view=view,
            evidence_round=evidence_round,
            duration_ms=duration_ms,
        )
        payload: dict[str, Any] = {
            "verification_results": [
                {
                    "evidence_round": evidence_round,
                    "result": result.model_dump(mode="json"),
                }
            ],
            "verification_invocations": [invocation.model_dump(mode="json")],
        }
        if error:
            payload["verification_errors"] = [
                {"view_name": view, "evidence_round": evidence_round, "error": error}
            ]
        return payload

    def _resolve_view_claims(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        if run.proposal is None:
            raise AgentError("graph invariant failed: resolver requires a proposal")
        evidence_round = run.evidence_round
        results = [
            ViewVerificationResult.model_validate(item["result"])
            for item in state.get("verification_results", [])
            if int(item.get("evidence_round", -1)) == evidence_round
        ]
        invocations = [
            ModelInvocation.model_validate(item)
            for item in state.get("verification_invocations", [])
            if int(item.get("evidence_round", -1)) == evidence_round
        ]
        known_invocations = {
            (item.raw_response_uri, item.request_kind, item.target_view)
            for item in run.model_invocations
        }
        run.model_invocations.extend(
            item
            for item in invocations
            if (item.raw_response_uri, item.request_kind, item.target_view)
            not in known_invocations
        )
        started = time.perf_counter()
        expected = set(
            EvidenceRiskReport.model_validate(state["risk_report"]).target_views
        )
        observed = {item.view_name for item in results}
        if results:
            run.proposal, report = resolve_view_verifications(
                run.proposal,
                results,
                self.config,
            )
        else:
            report = ConflictReport(
                resolved=False,
                evidence_round=evidence_round,
                reason_codes=["NO_VIEW_VERIFICATION_RESULT"],
                unresolved_views=sorted(expected),
            )
        missing = expected - observed
        if missing:
            report.resolved = False
            report.reason_codes = list(
                dict.fromkeys(report.reason_codes + ["VIEW_VERIFICATION_MISSING"])
            )
            report.unresolved_views = list(
                dict.fromkeys(report.unresolved_views + sorted(missing))
            )
        run.view_verifications.extend(
            item
            for item in results
            if not any(
                existing.view_name == item.view_name
                and existing.evidence_round == item.evidence_round
                and existing.summary == item.summary
                and existing.supporting_intervals == item.supporting_intervals
                for existing in run.view_verifications
            )
        )
        run.conflict_reports.append(report)
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "fan out one bounded verifier per suspicious view, then fuse typed "
                "claims deterministically without an extra fusion-model call"
            ),
            tool="compare_view_claims",
            status=TraceStatus.SUCCEEDED if report.resolved else TraceStatus.FAILED,
            started=started,
            input_summary={
                "round": evidence_round,
                "expected_views": sorted(expected),
                "model_calls": len(invocations),
            },
            output_summary=report.model_dump(mode="json"),
            error="; ".join(report.reason_codes) if not report.resolved else None,
        )
        return {"run": _run_payload(run)}

    def _refine_boundaries(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        if run.proposal is None:
            raise AgentError("graph invariant failed: proposal is required for refinement")
        started = time.perf_counter()
        run.proposal, run.refinements = refine_phase_boundaries(
            _as_episode(state["episode"]),
            run.proposal,
            self.config.sampling,
        )
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "check candidate boundaries against local motion peaks and apply only "
                "salient, order-preserving refinements"
            ),
            tool="refine_phase_boundaries",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "candidate_count": len(run.refinements),
                "applied_count": sum(item.applied for item in run.refinements),
            },
        )
        return {"run": _run_payload(run)}

    def _validate_annotation(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        if run.proposal is None:
            raise AgentError("graph invariant failed: proposal is required for validation")
        started = time.perf_counter()
        run.validation = validate_annotation(
            run.proposal,
            _as_inspection(state["inspection"]),
            self.config,
        )
        proposal_path = Path(state["output_uri"]) / "preannotation.json"
        write_json(proposal_path, run.proposal.model_dump(mode="json"))
        _record(
            run,
            state=AgentRunStatus.CURATING,
            decision=(
                "combine schema, time bounds, views, quality and cross-view agreement "
                "instead of trusting model confidence alone"
            ),
            tool="validate_annotation",
            status=TraceStatus.SUCCEEDED if run.validation.valid else TraceStatus.FAILED,
            started=started,
            output_summary=run.validation.model_dump(mode="json"),
            error="; ".join(run.validation.errors) or None,
        )
        return {"run": _run_payload(run)}

    def _after_validation(self, state: CurationGraphState) -> str:
        run = _as_run(state["run"])
        episode = _as_episode(state["episode"])
        unresolved = bool(run.conflict_reports and not run.conflict_reports[-1].resolved)
        needs_review = (
            self.config.require_human_confirmation
            or run.validation is None
            or not run.validation.valid
            or run.validation.composite_confidence < self.config.confidence.review_threshold
            or run.validation.view_consistency_score < 1
            or not episode.task.instruction
            or unresolved
        )
        return "review" if needs_review else "complete"

    def _create_review_task(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        if run.evidence is None:
            raise AgentError("graph invariant failed: review requires evidence")
        started = time.perf_counter()
        proposal_path = (
            Path(state["output_uri"]) / "preannotation.json"
            if run.proposal is not None
            else None
        )
        evidence_uri = (
            run.adaptive_evidence[-1].manifest_uri
            if run.adaptive_evidence
            else run.evidence.manifest_uri
        )
        run.review_task = create_review_task(
            _as_episode(state["episode"]),
            run.validation,
            run_id=f"{run.run_id}__r{run.evidence_round}",
            proposal_uri=str(proposal_path.resolve()) if proposal_path else None,
            evidence_manifest_uri=evidence_uri,
            review_threshold=self.config.confidence.review_threshold,
            model_failed=run.proposal is None,
        )
        if run.conflict_reports and not run.conflict_reports[-1].resolved:
            run.review_task.priority = type(run.review_task.priority).HIGH
            conflict = run.conflict_reports[-1]
            run.review_task.reasons.append(
                ReviewReason(
                    code="ADAPTIVE_EVIDENCE_UNRESOLVED",
                    message=(
                        "Targeted view verification remained unresolved: "
                        + ", ".join(conflict.reason_codes or conflict.unresolved_views)
                    ),
                    evidence_uris=[
                        item.manifest_uri
                        for item in run.adaptive_evidence
                        if item.manifest_uri
                    ],
                )
            )
        _record(
            run,
            state=AgentRunStatus.AWAITING_REVIEW,
            decision=(
                "persist the result as a proposal and pause before ground-truth or C2 status"
            ),
            tool="create_review_task",
            status=TraceStatus.SUCCEEDED,
            started=started,
            output_summary={
                "priority": run.review_task.priority.value,
                "reason_codes": [reason.code for reason in run.review_task.reasons],
                "evidence_round": run.evidence_round,
            },
        )
        return {"run": _run_payload(run)}

    def _finalize_preannotation(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        started = time.perf_counter()
        _record(
            run,
            state=AgentRunStatus.PREANNOTATED,
            decision="retain a guarded pre-annotation without granting C2",
            tool="finalize_preannotation",
            status=TraceStatus.SUCCEEDED,
            started=started,
        )
        return {"run": _run_payload(run)}

    @staticmethod
    def _human_review(state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        task = run.review_task
        decision = interrupt(
            {
                "kind": "semantic_review",
                "episode_id": run.episode_id,
                "run_id": run.run_id,
                "priority": task.priority.value if task else "unknown",
                "reason_codes": [reason.code for reason in task.reasons] if task else [],
                "evidence_round": run.evidence_round,
                "reanalyze_feedback_schema": {
                    "error_types": [
                        "outcome",
                        "object",
                        "phase_boundary",
                        "task_description",
                        "occlusion",
                        "other",
                    ],
                    "target_views": "list of known view names",
                    "interval": {"start_seconds": 0.0, "end_seconds": 1.0},
                    "comment": "optional",
                },
            }
        )
        if not isinstance(decision, dict):
            raise AgentError("human review resume payload must be an object")
        return {"review_decision": decision}

    @staticmethod
    def _after_human_review(state: CurationGraphState) -> str:
        action = state.get("review_decision", {}).get("action")
        if action == "reanalyze":
            return "reanalyze"
        if action in {"approve", "reject"}:
            return "finalize"
        raise AgentError(f"unsupported graph review action '{action}'")

    def _prepare_reanalysis(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        decision = state.get("review_decision", {})
        feedback = ReanalysisFeedback.model_validate(decision.get("feedback") or {})
        if feedback.comment is None and decision.get("comment"):
            feedback.comment = str(decision["comment"])
        run.reanalysis_feedback.append(feedback)
        started = time.perf_counter()
        _record(
            run,
            state=AgentRunStatus.REANALYSIS_REQUESTED,
            decision=(
                "convert human error type, target view and interval into the next "
                "bounded evidence round"
            ),
            tool="prepare_reanalysis",
            status=TraceStatus.SUCCEEDED,
            started=started,
            input_summary=feedback.model_dump(mode="json"),
        )
        next_round = run.evidence_round + 1
        report = self._risk_for(
            state | {"run": _run_payload(run)},
            feedback=feedback,
            evidence_round=next_round,
        )
        run.risk_reports.append(report)
        return {
            "run": _run_payload(run),
            "risk_report": report.model_dump(mode="json"),
            "reanalysis_feedback": feedback.model_dump(mode="json"),
        }

    @staticmethod
    def _after_reanalysis_preparation(state: CurationGraphState) -> str:
        return (
            "adaptive"
            if EvidenceRiskReport.model_validate(state["risk_report"]).needs_verification
            else "exhausted"
        )

    def _finalize_human_review(self, state: CurationGraphState) -> dict[str, Any]:
        run = _as_run(state["run"])
        decision = state.get("review_decision", {})
        action = decision.get("action")
        status_by_action = {
            "approve": AgentRunStatus.REVIEW_APPROVED,
            "reject": AgentRunStatus.REVIEW_REJECTED,
        }
        if action not in status_by_action:
            raise AgentError(f"unsupported final graph review action '{action}'")
        started = time.perf_counter()
        _record(
            run,
            state=status_by_action[action],
            decision="resume the persisted graph from a final human review decision",
            tool="human_review",
            status=TraceStatus.SUCCEEDED,
            started=started,
            input_summary={
                "action": action,
                "reviewer": decision.get("reviewer"),
                "review_record_uri": decision.get("review_record_uri"),
            },
        )
        return {"run": _run_payload(run)}


class _UnavailableVisionClient:
    provider = "checkpoint-resume"
    model_id = "unavailable"

    def generate(self, request: VlmRequest | ViewVerificationRequest) -> str:
        del request
        raise AgentError("model inference is unavailable while resuming a review decision")


def resume_human_review(
    *,
    config: AgentConfig,
    checkpointer: BaseCheckpointSaver[Any],
    thread_id: str,
    action: str,
    reviewer: str,
    review_record_uri: str,
    comment: str | None = None,
    feedback: ReanalysisFeedback | None = None,
    model: VisionLanguageModel | None = None,
) -> AgentRun:
    """Resume a paused graph; reanalysis requires an injected model backend."""

    if action == "reanalyze" and model is None:
        raise AgentError("reanalyze requires a configured VisionLanguageModel")
    agent = LangGraphSemanticCurationAgent(config, model or _UnavailableVisionClient())
    graph = agent.build(checkpointer)
    graph_config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 64,
    }
    graph.invoke(
        Command(
            resume={
                "action": action,
                "reviewer": reviewer,
                "review_record_uri": review_record_uri,
                "comment": comment,
                "feedback": feedback.model_dump(mode="json") if feedback else None,
                "resumed_at": datetime.now(UTC).isoformat(),
            }
        ),
        config=graph_config,
    )
    snapshot = graph.get_state(graph_config)
    return _as_run(snapshot.values["run"])
