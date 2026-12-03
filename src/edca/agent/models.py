"""Typed contracts for semantic pre-annotation, Agent traces and review routing."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskOutcome(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    UNCERTAIN = "uncertain"


class PhaseLabel(StrEnum):
    IDLE = "idle"
    APPROACH = "approach"
    CONTACT_OR_GRASP = "contact_or_grasp"
    MANIPULATE_OR_TRANSPORT = "manipulate_or_transport"
    RELEASE = "release"
    RETRACT = "retract"
    RECOVERY = "recovery"
    FAILURE = "failure"


class AgentRunStatus(StrEnum):
    RECEIVED = "received"
    VALIDATING = "validating"
    QC_BLOCKED = "qc_blocked"
    CURATING = "curating"
    PREANNOTATED = "preannotated"
    AWAITING_REVIEW = "awaiting_review"
    REVIEW_APPROVED = "review_approved"
    REVIEW_REJECTED = "review_rejected"
    REANALYSIS_REQUESTED = "reanalysis_requested"
    FAILED = "failed"


class AgentRoute(StrEnum):
    QC_BLOCKED = "qc_blocked"
    SINGLE_VIEW = "single_view_semantic"
    MULTI_VIEW = "multi_view_semantic"
    TASK_RECOVERY = "task_recovery"


class TraceStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class ReviewPriority(StrEnum):
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class EvidenceToolName(StrEnum):
    SAMPLE_FRAMES = "sample_frames"
    SAMPLE_WINDOW = "sample_window"
    GET_MOTION_PEAKS = "get_motion_peaks"


class VerificationDecision(StrEnum):
    CONFIRM = "confirm"
    CORRECT = "correct"
    UNCERTAIN = "uncertain"


class ReanalysisErrorType(StrEnum):
    OUTCOME = "outcome"
    OBJECT = "object"
    PHASE_BOUNDARY = "phase_boundary"
    TASK_DESCRIPTION = "task_description"
    OCCLUSION = "occlusion"
    OTHER = "other"


class TimeInterval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def positive_interval(self) -> TimeInterval:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        return self


class EvidenceRequest(BaseModel):
    """A model suggestion that is executed only after deterministic policy checks."""

    model_config = ConfigDict(extra="forbid")

    tool: EvidenceToolName
    view_name: str
    reason: str
    timestamps_seconds: list[float] = Field(default_factory=list)
    interval: TimeInterval | None = None
    top_k: int = Field(default=3, ge=1, le=8)


class EvidenceAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sufficient: bool = True
    uncertainty_reasons: list[str] = Field(default_factory=list)
    suspicious_views: list[str] = Field(default_factory=list)
    suspicious_intervals: list[TimeInterval] = Field(default_factory=list)
    requested_evidence: list[EvidenceRequest] = Field(default_factory=list)


class EvidenceFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_name: str
    timestamp_seconds: float = Field(ge=0)
    frame_index: int = Field(ge=0)
    image_uri: str
    motion_score: float | None = Field(default=None, ge=0)


class EvidenceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    sampling_strategy: str
    frames: list[EvidenceFrame]
    contact_sheets: dict[str, str] = Field(default_factory=dict)
    manifest_uri: str | None = None
    evidence_round: int = Field(default=0, ge=0)
    request_id: str | None = None


class EpisodeInspection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    capability_level: str
    quality_status: str | None
    task_instruction: str | None
    duration_seconds: float
    video_views: list[str]
    modalities: list[str]
    has_state: bool
    has_action: bool
    has_timestamp: bool


class SemanticSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: PhaseLabel
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    description: str
    evidence_views: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def positive_interval(self) -> SemanticSegment:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("segment end_seconds must be greater than start_seconds")
        return self


class ViewAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_name: str
    outcome: TaskOutcome
    summary: str
    confidence: float = Field(ge=0, le=1)


class SemanticAnnotation(BaseModel):
    """VLM proposal only; it is not an approved ground-truth label."""

    model_config = ConfigDict(extra="forbid")

    annotation_version: str = "0.1.0"
    task_description: str
    objects: list[str] = Field(default_factory=list)
    outcome: TaskOutcome
    segments: list[SemanticSegment] = Field(default_factory=list)
    anomalies: list[str] = Field(default_factory=list)
    view_assessments: list[ViewAssessment] = Field(default_factory=list)
    overall_confidence: float = Field(ge=0, le=1)


class SemanticProposalEnvelope(BaseModel):
    """Global model output: proposal plus an explicit evidence sufficiency decision."""

    model_config = ConfigDict(extra="forbid")

    annotation: SemanticAnnotation
    evidence_assessment: EvidenceAssessment = Field(default_factory=EvidenceAssessment)


class AnnotationCorrection(BaseModel):
    """Typed, conservative correction proposed by one view verifier."""

    model_config = ConfigDict(extra="forbid")

    task_description: str | None = None
    objects: list[str] | None = None
    outcome: TaskOutcome | None = None
    segments: list[SemanticSegment] | None = None
    rationale: str


class ViewVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    view_name: str
    evidence_round: int = Field(default=0, ge=0)
    decision: VerificationDecision
    summary: str
    confidence: float = Field(ge=0, le=1)
    supporting_intervals: list[TimeInterval] = Field(default_factory=list)
    correction: AnnotationCorrection | None = None

    @model_validator(mode="after")
    def correction_matches_decision(self) -> ViewVerificationResult:
        if self.decision == VerificationDecision.CORRECT and self.correction is None:
            raise ValueError("decision=correct requires a typed correction")
        return self


class EvidenceRiskReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needs_verification: bool
    reason_codes: list[str] = Field(default_factory=list)
    target_views: list[str] = Field(default_factory=list)
    target_intervals: list[TimeInterval] = Field(default_factory=list)
    planned_requests: list[EvidenceRequest] = Field(default_factory=list)
    evidence_round: int = Field(default=0, ge=0)


class EvidenceToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    tool: EvidenceToolName
    view_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: TraceStatus
    evidence_round: int = Field(ge=0)
    evidence_manifest_uri: str | None = None
    cache_hit: bool = False
    duration_ms: int = Field(ge=0)
    error: str | None = None


class ConflictReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolved: bool
    evidence_round: int = Field(default=0, ge=0)
    reason_codes: list[str] = Field(default_factory=list)
    verified_views: list[str] = Field(default_factory=list)
    applied_corrections: list[str] = Field(default_factory=list)
    unresolved_views: list[str] = Field(default_factory=list)


class ReanalysisFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error_types: list[ReanalysisErrorType] = Field(default_factory=list)
    target_views: list[str] = Field(default_factory=list)
    interval: TimeInterval | None = None
    comment: str | None = None


class BoundaryRefinement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segment_index: int = Field(ge=0)
    boundary: str
    proposed_seconds: float = Field(ge=0)
    refined_seconds: float = Field(ge=0)
    motion_score: float = Field(ge=0)
    applied: bool


class AnnotationValidation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    known_views: list[str] = Field(default_factory=list)
    structure_score: float = Field(ge=0, le=1)
    view_consistency_score: float = Field(ge=0, le=1)
    composite_confidence: float = Field(ge=0, le=1)


class ReviewReason(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    evidence_uris: list[str] = Field(default_factory=list)


class ReviewTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_version: str = "0.1.0"
    review_id: str
    episode_id: str
    priority: ReviewPriority
    status: str = "pending"
    reasons: list[ReviewReason]
    proposal_uri: str | None = None
    agent_run_uri: str | None = None
    evidence_manifest_uri: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ModelInvocation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model_id: str
    prompt_version: str
    attempt_count: int = Field(ge=0)
    response_sha256: str | None = None
    raw_response_uri: str | None = None
    request_kind: str = "global_proposal"
    target_view: str | None = None
    evidence_round: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)


class AgentTraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: int = Field(ge=0)
    state: AgentRunStatus
    decision: str
    tool: str
    status: TraceStatus
    started_at: datetime
    duration_ms: int = Field(ge=0)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class AgentRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_version: str = "0.3.0"
    run_id: str
    episode_id: str
    agent_id: str
    agent_version: str
    status: AgentRunStatus
    route: AgentRoute | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source_manifest_uri: str
    orchestration_engine: str = "native"
    checkpoint_uri: str | None = None
    checkpoint_thread_id: str | None = None
    quality_report_uri: str | None = None
    evidence: EvidenceBundle | None = None
    adaptive_evidence: list[EvidenceBundle] = Field(default_factory=list)
    proposal: SemanticAnnotation | None = None
    evidence_assessment: EvidenceAssessment | None = None
    risk_reports: list[EvidenceRiskReport] = Field(default_factory=list)
    evidence_tool_calls: list[EvidenceToolCall] = Field(default_factory=list)
    view_verifications: list[ViewVerificationResult] = Field(default_factory=list)
    conflict_reports: list[ConflictReport] = Field(default_factory=list)
    reanalysis_feedback: list[ReanalysisFeedback] = Field(default_factory=list)
    evidence_round: int = Field(default=0, ge=0)
    refinements: list[BoundaryRefinement] = Field(default_factory=list)
    validation: AnnotationValidation | None = None
    review_task: ReviewTask | None = None
    model_invocation: ModelInvocation | None = None
    model_invocations: list[ModelInvocation] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)


class AgentDatasetSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary_version: str = "0.3.0"
    dataset_id: str
    orchestration_engine: str = "langgraph"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    episode_count: int = Field(ge=0)
    preannotated_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    qc_blocked_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    adaptive_episode_count: int = Field(default=0, ge=0)
    model_call_count: int = Field(default=0, ge=0)
    verification_call_count: int = Field(default=0, ge=0)
    evidence_tool_call_count: int = Field(default=0, ge=0)
    routes: dict[str, int] = Field(default_factory=dict)
    runs: dict[str, str] = Field(default_factory=dict)


class RouteGoldenCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    expected_route: AgentRoute
    observed_route: AgentRoute | None
    expected_status: AgentRunStatus
    observed_status: AgentRunStatus
    passed: bool


class AgentRouteEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_version: str = "0.1.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    case_count: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    route_accuracy: float = Field(ge=0, le=1)
    cases: list[RouteGoldenCaseResult]
