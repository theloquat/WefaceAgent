"""LangChain-backed, provider-neutral VLM protocol plus deterministic replay."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ConfigDict, ValidationError

from edca.agent.models import (
    EpisodeInspection,
    EvidenceBundle,
    EvidenceRiskReport,
    ModelInvocation,
    ReanalysisFeedback,
    SemanticAnnotation,
    SemanticProposalEnvelope,
    ViewVerificationResult,
)
from edca.errors import AgentError


class VlmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    prompt_version: str
    source_task: str | None
    inspection: EpisodeInspection
    evidence: EvidenceBundle
    route: str | None = None
    route_instructions: str | None = None
    correction: str | None = None


class ViewVerificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    prompt_version: str
    source_task: str | None
    inspection: EpisodeInspection
    target_view: str
    evidence: EvidenceBundle
    prior_annotation: SemanticAnnotation
    risk_report: EvidenceRiskReport
    evidence_round: int = 1
    feedback: ReanalysisFeedback | None = None
    correction: str | None = None


class VisionLanguageModel(Protocol):
    provider: str
    model_id: str

    def generate(self, request: VlmRequest | ViewVerificationRequest) -> str: ...


@dataclass
class VlmCallResult:
    annotation: SemanticAnnotation | None
    invocation: ModelInvocation
    raw_responses: list[str]
    error: str | None


def _prompt(request: VlmRequest) -> str:
    views = ", ".join(request.inspection.video_views)
    task = request.source_task or "<missing; infer a candidate and mark uncertain>"
    correction = (
        f"\nPrevious output error. Correct it without commentary:\n{request.correction}"
        if request.correction
        else ""
    )
    route = request.route or "unspecified"
    route_instructions = request.route_instructions or "Use only the supplied evidence."
    return f"""You pre-annotate embodied-AI demonstration videos.
Return exactly one JSON object matching SemanticProposalEnvelope.

Episode: {request.episode_id}
Source task: {task}
Duration: {request.inspection.duration_seconds:.3f} seconds
Views: {views}
Route: {route}
Route policy: {route_instructions}

Rules:
- Describe only visually supported task semantics.
- Use only known view names in evidence_views and view_assessments.
- Segment times must be ordered, non-overlapping and inside the Episode duration.
- Allowed phase labels come from the JSON schema.
- Never invent robot state, action, pose, calibration or precise synchronization.
- Use outcome=uncertain when evidence is insufficient.
- confidence is evidence confidence, not a guarantee of correctness.
- Put the candidate label in annotation.
- In evidence_assessment, explicitly state whether the supplied coarse evidence is
  sufficient. If not, request only sample_frames, sample_window or get_motion_peaks.
- Evidence requests are suggestions. A deterministic policy validates view names,
  time ranges and budgets before any tool runs.
{correction}"""


def _verification_prompt(request: ViewVerificationRequest) -> str:
    feedback = (
        json.dumps(request.feedback.model_dump(mode="json"), ensure_ascii=False)
        if request.feedback
        else "none"
    )
    correction = (
        f"\nPrevious output error. Correct it without commentary:\n{request.correction}"
        if request.correction
        else ""
    )
    return f"""You are a bounded view verifier for embodied-AI video annotations.
Return exactly one JSON object matching ViewVerificationResult.

Episode: {request.episode_id}
Target view: {request.target_view}
Task: {request.source_task or "<missing>"}
Evidence round: {request.evidence_round}
Risk reasons: {", ".join(request.risk_report.reason_codes)}
Human feedback: {feedback}
Prior annotation:
{request.prior_annotation.model_dump_json()}

Rules:
- Judge only the target view and supplied coarse/adaptive evidence.
- decision=confirm only when this view supports the prior claim.
- decision=correct requires a typed correction and confidence-supported rationale.
- decision=uncertain when the evidence remains occluded or ambiguous.
- Do not invent state, action, pose, calibration, synchronization or unseen events.
- Use only times inside the Episode and only the exact target view name.
{correction}"""


def _image_data_url(path: Path) -> str:
    try:
        encoded = base64.b64encode(path.read_bytes()).decode()
    except OSError as exc:
        raise AgentError(f"cannot read VLM evidence image '{path}': {exc}") from exc
    suffix = path.suffix.lower()
    media_type = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{media_type};base64,{encoded}"


class LangChainVisionClient:
    """Normalize any LangChain chat model into EDCA's structured VLM contract."""

    def __init__(
        self,
        chat_model: Any,
        *,
        provider: str,
        model_id: str,
        structured_output_method: str = "json_schema",
    ) -> None:
        allowed_methods = {"json_schema", "function_calling", "json_mode"}
        if structured_output_method not in allowed_methods:
            raise AgentError(
                f"unsupported structured output method '{structured_output_method}'; "
                f"use one of {sorted(allowed_methods)}"
            )
        self.provider = provider
        self.model_id = model_id
        self._model = chat_model
        self._method = cast(
            Literal["json_schema", "function_calling", "json_mode"],
            structured_output_method,
        )

    def _structured_for(self, schema: type[BaseModel]) -> Runnable[Any, Any]:
        try:
            return self._model.with_structured_output(
                schema,
                method=self._method,
                include_raw=True,
            )
        except Exception as exc:
            raise AgentError(
                f"{self.provider}/{self.model_id} cannot provide "
                f"'{self._method}' structured output for {schema.__name__}: {exc}"
            ) from exc

    @classmethod
    def from_provider(
        cls,
        *,
        provider: str,
        model_id: str,
        base_url: str | None = None,
        temperature: float = 0.1,
        structured_output_method: str = "json_schema",
    ) -> LangChainVisionClient:
        """Create a provider integration loaded by LangChain.

        Provider packages remain explicit dependencies. For example, an OpenAI
        deployment additionally installs ``langchain-openai`` and supplies its
        API key through the provider's standard environment variable.
        """

        kwargs: dict[str, Any] = {"temperature": temperature}
        if base_url:
            kwargs["base_url"] = base_url
        try:
            model = init_chat_model(
                model_id,
                model_provider=provider,
                **kwargs,
            )
        except Exception as exc:
            raise AgentError(
                f"cannot initialize LangChain provider '{provider}' for "
                f"model '{model_id}': {exc}"
            ) from exc
        return cls(
            model,
            provider=provider,
            model_id=model_id,
            structured_output_method=structured_output_method,
        )

    def generate(self, request: VlmRequest | ViewVerificationRequest) -> str:
        is_verification = isinstance(request, ViewVerificationRequest)
        schema: type[BaseModel] = (
            ViewVerificationResult if is_verification else SemanticProposalEnvelope
        )
        prompt = _verification_prompt(request) if is_verification else _prompt(request)
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for uri in request.evidence.contact_sheets.values():
            content.append(
                {
                    "type": "image_url",
                    "image_url": _image_data_url(Path(uri)),
                }
            )
        try:
            response = self._structured_for(schema).invoke([HumanMessage(content=content)])
        except Exception as exc:
            raise AgentError(
                f"LangChain VLM request failed for {self.provider}/{self.model_id}: {exc}"
            ) from exc

        parsed = response.get("parsed") if isinstance(response, dict) else response
        parsing_error = response.get("parsing_error") if isinstance(response, dict) else None
        if parsing_error is not None:
            raise AgentError(f"LangChain structured output failed: {parsing_error}")
        try:
            if isinstance(parsed, schema):
                result = parsed
            elif not is_verification and isinstance(parsed, SemanticAnnotation):
                result = SemanticProposalEnvelope(annotation=parsed)
            else:
                result = schema.model_validate(parsed)
        except (TypeError, ValidationError) as exc:
            raise AgentError(f"LangChain returned no valid {schema.__name__}: {exc}") from exc
        return result.model_dump_json()


class OllamaVisionClient(LangChainVisionClient):
    """Ollama vision integration implemented through ``langchain-ollama``."""

    provider = "ollama"

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 180,
        chat_model: Any | None = None,
    ) -> None:
        if chat_model is None:
            chat_model = ChatOllama(
                model=model_id,
                base_url=base_url.rstrip("/"),
                temperature=0.1,
                client_kwargs={"timeout": timeout_seconds},
            )
        super().__init__(chat_model, provider="ollama", model_id=model_id)


class ReplayVlmClient:
    """Deterministic recorded responses for tests and an offline workflow demo."""

    provider = "replay"

    def __init__(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AgentError(f"cannot load replay VLM responses '{path}': {exc}") from exc
        self.model_id = str(payload.get("model_id", "recorded-vlm-fixture"))
        self._episodes: dict[str, list[Any]] = payload.get("episodes", {})
        self._default: list[Any] = payload.get("default", [])
        self._attempts: dict[str, int] = {}

    def generate(self, request: VlmRequest | ViewVerificationRequest) -> str:
        responses = self._episodes.get(request.episode_id, self._default)
        if not responses:
            raise AgentError(f"no replay response for Episode '{request.episode_id}'")
        key = (
            f"{request.episode_id}:verify:{request.target_view}"
            if isinstance(request, ViewVerificationRequest)
            else f"{request.episode_id}:global"
        )
        attempt = self._attempts.get(key, 0)
        self._attempts[key] = attempt + 1
        value = responses[min(attempt, len(responses) - 1)]
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _json_object(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("response does not contain a JSON object")
    return stripped[start : end + 1]


def parse_proposal_response(raw: str) -> SemanticProposalEnvelope:
    payload = _json_object(raw)
    try:
        return SemanticProposalEnvelope.model_validate_json(payload)
    except ValidationError:
        return SemanticProposalEnvelope(
            annotation=SemanticAnnotation.model_validate_json(payload)
        )


def parse_semantic_response(raw: str) -> SemanticAnnotation:
    return parse_proposal_response(raw).annotation


def parse_verification_response(raw: str) -> ViewVerificationResult:
    return ViewVerificationResult.model_validate_json(_json_object(raw))


def invoke_semantic_model(
    client: VisionLanguageModel,
    request: VlmRequest,
    *,
    max_attempts: int,
    raw_response_path: Path,
    annotation_validator: Callable[[SemanticAnnotation], list[str]] | None = None,
) -> VlmCallResult:
    raw_responses: list[str] = []
    annotation: SemanticAnnotation | None = None
    error: str | None = None
    attempt_count = 0
    for _ in range(max_attempts):
        attempt_count += 1
        try:
            raw = client.generate(request)
            raw_responses.append(raw)
            annotation = parse_semantic_response(raw)
            if annotation_validator is not None:
                semantic_errors = annotation_validator(annotation)
                if semantic_errors:
                    error = "; ".join(semantic_errors)
                    request = request.model_copy(update={"correction": error})
                    continue
            error = None
            break
        except (AgentError, ValueError, ValidationError, json.JSONDecodeError) as exc:
            error = str(exc)
            request = request.model_copy(update={"correction": error})

    raw_response_path.parent.mkdir(parents=True, exist_ok=True)
    raw_response_path.write_text(
        json.dumps(
            {"responses": raw_responses, "final_error": error},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(raw_responses[-1].encode()).hexdigest() if raw_responses else None
    return VlmCallResult(
        annotation=annotation,
        invocation=ModelInvocation(
            provider=client.provider,
            model_id=client.model_id,
            prompt_version=request.prompt_version,
            attempt_count=attempt_count,
            response_sha256=digest,
            raw_response_uri=str(raw_response_path.resolve()),
        ),
        raw_responses=raw_responses,
        error=error,
    )
