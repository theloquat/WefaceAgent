"""Agent-trajectory checks for cost, tool-policy and recovery behavior."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from edca.agent import AgentConfig, AgentRun
from edca.agent.models import AgentRunStatus, TraceStatus
from edca.agent.tools import write_json
from edca.domain import DatasetManifest
from edca.errors import EdcaError


class TrajectoryCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    workflow_completed: bool
    budget_compliant: bool
    tool_policy_compliant: bool
    checkpoint_recoverable: bool
    global_model_calls: int = Field(ge=0)
    verification_model_calls: int = Field(ge=0)
    evidence_tool_calls: int = Field(ge=0)
    evidence_rounds: int = Field(ge=0)
    failed_trace_steps: int = Field(ge=0)
    violations: list[str] = Field(default_factory=list)


class AgentTrajectoryEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_version: str = "0.1.0"
    dataset_id: str
    case_count: int = Field(ge=0)
    workflow_completion_rate: float = Field(ge=0, le=1)
    budget_compliance_rate: float = Field(ge=0, le=1)
    tool_policy_compliance_rate: float = Field(ge=0, le=1)
    checkpoint_recoverability_rate: float = Field(ge=0, le=1)
    total_model_calls: int = Field(ge=0)
    total_verification_calls: int = Field(ge=0)
    total_evidence_tool_calls: int = Field(ge=0)
    cases: list[TrajectoryCaseResult]
    disclaimer: str


def _case(run: AgentRun, config: AgentConfig) -> TrajectoryCaseResult:
    global_calls = sum(
        item.attempt_count
        for item in run.model_invocations
        if item.request_kind == "global_proposal"
    )
    if not run.model_invocations and run.model_invocation is not None:
        global_calls = run.model_invocation.attempt_count
    verification_calls = sum(
        item.attempt_count
        for item in run.model_invocations
        if item.request_kind == "view_verification"
    )
    violations: list[str] = []

    initial_verification_calls = sum(
        item.attempt_count
        for item in run.model_invocations
        if item.request_kind == "view_verification" and item.evidence_round == 1
    )
    if global_calls + initial_verification_calls > config.adaptive_evidence.max_initial_vlm_calls:
        violations.append("INITIAL_VLM_CALL_BUDGET_EXCEEDED")
    if run.evidence_round > config.adaptive_evidence.max_evidence_rounds:
        violations.append("EVIDENCE_ROUND_BUDGET_EXCEEDED")
    for evidence_round in range(1, run.evidence_round + 1):
        calls = [
            item for item in run.evidence_tool_calls if item.evidence_round == evidence_round
        ]
        if len(calls) > config.adaptive_evidence.max_tool_calls_per_round:
            violations.append(f"TOOL_CALL_BUDGET_EXCEEDED_R{evidence_round}")
    if sum(len(item.frames) for item in run.adaptive_evidence) > (
        config.adaptive_evidence.max_added_frames_per_episode
    ):
        violations.append("ADDED_FRAME_BUDGET_EXCEEDED")

    allowed_tools = {
        "sample_frames",
        "sample_window",
        "get_motion_peaks",
    }
    unexpected = {
        item.tool.value for item in run.evidence_tool_calls if item.tool.value not in allowed_tools
    }
    if unexpected:
        violations.append(f"DISALLOWED_EVIDENCE_TOOLS:{sorted(unexpected)}")
    if run.route and run.route.value == "qc_blocked":
        if any(item.request_kind == "global_proposal" for item in run.model_invocations):
            violations.append("MODEL_CALLED_AFTER_QC_BLOCK")

    checkpoint_recoverable = (
        run.orchestration_engine != "langgraph"
        or (
            bool(run.checkpoint_uri)
            and bool(run.checkpoint_thread_id)
            and Path(run.checkpoint_uri or "").is_file()
        )
    )
    if not checkpoint_recoverable:
        violations.append("LANGGRAPH_CHECKPOINT_UNAVAILABLE")
    workflow_completed = run.status not in {
        AgentRunStatus.RECEIVED,
        AgentRunStatus.VALIDATING,
        AgentRunStatus.CURATING,
        AgentRunStatus.FAILED,
    }
    failed_steps = sum(item.status == TraceStatus.FAILED for item in run.trace)
    return TrajectoryCaseResult(
        episode_id=run.episode_id,
        workflow_completed=workflow_completed,
        budget_compliant=not any("BUDGET" in item for item in violations),
        tool_policy_compliant=not any(
            item.startswith(("DISALLOWED", "MODEL_CALLED")) for item in violations
        ),
        checkpoint_recoverable=checkpoint_recoverable,
        global_model_calls=global_calls,
        verification_model_calls=verification_calls,
        evidence_tool_calls=len(run.evidence_tool_calls),
        evidence_rounds=run.evidence_round,
        failed_trace_steps=failed_steps,
        violations=violations,
    )


def evaluate_agent_trajectories(
    manifest_path: Path,
    config: AgentConfig,
    output: Path,
) -> AgentTrajectoryEvaluationReport:
    try:
        manifest = DatasetManifest.model_validate_json(
            manifest_path.expanduser().resolve().read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise EdcaError(f"cannot load Agent manifest '{manifest_path}': {exc}") from exc
    cases: list[TrajectoryCaseResult] = []
    for episode in manifest.episodes:
        uri = episode.semantic.agent_run_uri if episode.semantic else None
        if not uri:
            continue
        try:
            run = AgentRun.model_validate_json(Path(uri).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EdcaError(f"cannot load AgentRun for '{episode.episode_id}': {exc}") from exc
        cases.append(_case(run, config))
    count = len(cases)
    report = AgentTrajectoryEvaluationReport(
        dataset_id=manifest.dataset_id,
        case_count=count,
        workflow_completion_rate=(
            sum(item.workflow_completed for item in cases) / count if count else 0
        ),
        budget_compliance_rate=(
            sum(item.budget_compliant for item in cases) / count if count else 0
        ),
        tool_policy_compliance_rate=(
            sum(item.tool_policy_compliant for item in cases) / count if count else 0
        ),
        checkpoint_recoverability_rate=(
            sum(item.checkpoint_recoverable for item in cases) / count if count else 0
        ),
        total_model_calls=sum(
            item.global_model_calls + item.verification_model_calls for item in cases
        ),
        total_verification_calls=sum(item.verification_model_calls for item in cases),
        total_evidence_tool_calls=sum(item.evidence_tool_calls for item in cases),
        cases=cases,
        disclaimer=(
            "Trajectory checks validate orchestration, budgets and guardrails. They do "
            "not measure semantic accuracy; compare proposals with independent human "
            "gold labels for that purpose."
        ),
    )
    write_json(
        output.expanduser().resolve() / "agent_trajectory_evaluation.json",
        report.model_dump(mode="json"),
    )
    return report
