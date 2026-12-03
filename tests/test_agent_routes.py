from __future__ import annotations

import json
import shutil
from pathlib import Path

from edca.agent import AgentConfig, AgentRoute, AgentRunStatus, AgentService
from edca.agent.vlm import ViewVerificationRequest, VlmRequest
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.quality import QualityRuleSet, QualityService


class SequenceVlm:
    provider = "test"
    model_id = "sequence-vlm"

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0
        self.requests: list[VlmRequest] = []

    def generate(self, request: VlmRequest) -> str:
        self.requests.append(request)
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


class MustNotRunVlm:
    provider = "test"
    model_id = "must-not-run"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, request: VlmRequest) -> str:
        del request
        self.calls += 1
        raise AssertionError("VLM must not run for a QC-blocked Episode")


def _annotation(views: list[str], outcomes: list[str] | None = None) -> str:
    outcomes = outcomes or ["success"] * len(views)
    payload = {
        "task_description": "pick up the cup and place it in the bin",
        "objects": ["cup", "bin"],
        "outcome": "success",
        "segments": [
            {
                "label": "approach",
                "start_seconds": 0.0,
                "end_seconds": 0.7,
                "description": "approach the cup",
                "evidence_views": views,
                "confidence": 0.9,
            },
            {
                "label": "manipulate_or_transport",
                "start_seconds": 0.7,
                "end_seconds": 1.8,
                "description": "move the cup",
                "evidence_views": views,
                "confidence": 0.85,
            },
        ],
        "anomalies": [],
        "view_assessments": [
            {
                "stream_name": view,
                "outcome": outcome,
                "summary": f"{view} assessment",
                "confidence": 0.88,
            }
            for view, outcome in zip(views, outcomes, strict=True)
        ],
        "overall_confidence": 0.88,
    }
    return json.dumps(payload)


def _curated_generic(
    root: Path,
    *,
    task: bool = True,
    include_right: bool = True,
) -> Path:
    source = root / "generic_source"
    shutil.copytree("samples/generic_multiview", source)
    if not task:
        (source / "episode_0001" / "task.json").write_text("{}\n", encoding="utf-8")
    if not include_right:
        (source / "episode_0001" / "right.mp4").unlink()
    service = IngestionService()
    manifest = service.ingest(
        source,
        YamlDatasetProfile.load(Path("configs/profiles/generic_multiview.yaml")),
    )
    manifest_path = service.write_manifest(manifest, root / "manifest")
    QualityService(QualityRuleSet.load(Path("configs/quality_rules.yaml"))).run(
        manifest_path,
        root / "quality",
    )
    return root / "quality" / "curated_manifest.json"


def _curated_lerobot(root: Path) -> Path:
    source = root / "lerobot_source"
    shutil.copytree("samples/lerobot_v3", source)
    service = IngestionService()
    manifest = service.ingest(
        source,
        YamlDatasetProfile.load(Path("configs/profiles/lerobot_standard_v3.yaml")),
    )
    manifest_path = service.write_manifest(manifest, root / "manifest")
    QualityService(QualityRuleSet.load(Path("configs/quality_rules.yaml"))).run(
        manifest_path,
        root / "quality",
    )
    return root / "quality" / "curated_manifest.json"


def _config() -> AgentConfig:
    return AgentConfig.load(Path("configs/agent.yaml"))


def test_multi_view_agent_generates_evidence_trace_and_review(tmp_path: Path) -> None:
    manifest = _curated_generic(tmp_path)
    views = ["camera.head.rgb", "camera.left_hand.rgb", "camera.right_hand.rgb"]
    model = SequenceVlm([_annotation(views)])

    agent_manifest, summary, runs = AgentService(_config(), model).run(
        manifest,
        tmp_path / "agent",
    )
    run = runs[0]

    assert run.route == AgentRoute.MULTI_VIEW
    assert run.orchestration_engine == "langgraph"
    assert run.checkpoint_thread_id == run.run_id
    assert Path(run.checkpoint_uri).is_file()  # type: ignore[arg-type]
    assert run.status == AgentRunStatus.AWAITING_REVIEW
    assert summary.preannotated_count == 1
    assert summary.model_call_count == 1
    assert len(run.evidence.frames) == 18  # type: ignore[union-attr]
    assert set(run.evidence.contact_sheets) == set(views)  # type: ignore[union-attr]
    assert [step.tool for step in run.trace] == [
        "inspect_episode",
        "get_quality_report",
        "route_episode",
        "sample_evidence",
        "propose_task_semantics",
        "detect_evidence_risk",
        "refine_phase_boundaries",
        "validate_annotation",
        "create_review_task",
    ]
    episode = agent_manifest.episodes[0]
    assert episode.capability.level.value == "C1_QUALITY_CHECKED"
    assert episode.semantic is not None
    assert episode.semantic.status == "awaiting_review"
    assert Path(episode.semantic.proposal_uri).is_file()  # type: ignore[arg-type]
    assert model.requests[0].route == AgentRoute.MULTI_VIEW.value
    assert "one view_assessment per view" in model.requests[0].route_instructions  # type: ignore[operator]


def test_adaptive_agent_targets_one_view_without_triple_calling(tmp_path: Path) -> None:
    manifest = _curated_generic(tmp_path)
    views = ["camera.head.rgb", "camera.left_hand.rgb", "camera.right_hand.rgb"]
    envelope = {
        "annotation": json.loads(_annotation(views)),
        "evidence_assessment": {
            "sufficient": False,
            "uncertainty_reasons": ["release is partially occluded"],
            "suspicious_views": ["camera.right_hand.rgb"],
            "suspicious_intervals": [
                {"start_seconds": 1.2, "end_seconds": 1.8},
            ],
            "requested_evidence": [
                {
                    "tool": "sample_window",
                    "view_name": "camera.right_hand.rgb",
                    "reason": "inspect the release interval",
                    "interval": {"start_seconds": 1.2, "end_seconds": 1.8},
                    "top_k": 3,
                }
            ],
        },
    }
    verification = {
        "view_name": "camera.right_hand.rgb",
        "decision": "confirm",
        "summary": "the right-hand view confirms release",
        "confidence": 0.91,
        "supporting_intervals": [{"start_seconds": 1.3, "end_seconds": 1.75}],
    }
    model = SequenceVlm([json.dumps(envelope), json.dumps(verification)])

    _, summary, runs = AgentService(_config(), model).run(
        manifest,
        tmp_path / "agent",
    )
    run = runs[0]

    assert model.calls == 2
    assert isinstance(model.requests[0], VlmRequest)
    assert isinstance(model.requests[1], ViewVerificationRequest)
    assert model.requests[1].target_view == "camera.right_hand.rgb"
    assert len(run.evidence_tool_calls) == 1
    assert run.evidence_tool_calls[0].tool.value == "sample_window"
    assert len(run.view_verifications) == 1
    assert run.conflict_reports[-1].resolved
    assert summary.adaptive_episode_count == 1
    assert summary.model_call_count == 2
    assert summary.verification_call_count == 1


def test_single_view_episode_selects_single_view_route(tmp_path: Path) -> None:
    manifest = _curated_lerobot(tmp_path)
    model = SequenceVlm([_annotation(["observation.images.head"])])

    _, _, runs = AgentService(_config(), model).run(manifest, tmp_path / "agent")

    assert runs[0].route == AgentRoute.SINGLE_VIEW
    assert runs[0].validation is not None
    assert runs[0].validation.valid


def test_qc_blocked_episode_stops_before_vlm(tmp_path: Path) -> None:
    manifest = _curated_generic(tmp_path, include_right=False)
    model = MustNotRunVlm()

    _, summary, runs = AgentService(_config(), model).run(
        manifest,
        tmp_path / "agent",
    )

    assert runs[0].route == AgentRoute.QC_BLOCKED
    assert runs[0].status == AgentRunStatus.QC_BLOCKED
    assert summary.qc_blocked_count == 1
    assert model.calls == 0


def test_missing_task_uses_recovery_route_and_forces_high_priority_review(
    tmp_path: Path,
) -> None:
    manifest = _curated_generic(tmp_path, task=False)
    views = ["camera.head.rgb", "camera.left_hand.rgb", "camera.right_hand.rgb"]
    model = SequenceVlm([_annotation(views)])

    _, _, runs = AgentService(_config(), model).run(manifest, tmp_path / "agent")
    run = runs[0]
    reasons = {reason.code for reason in run.review_task.reasons}  # type: ignore[union-attr]

    assert run.route == AgentRoute.TASK_RECOVERY
    assert model.requests[0].route == AgentRoute.TASK_RECOVERY.value
    assert "source task is missing" in model.requests[0].route_instructions.lower()  # type: ignore[union-attr]
    assert run.validation is not None
    assert run.validation.composite_confidence <= _config().confidence.task_recovery_cap
    assert "SOURCE_TASK_MISSING" in reasons
    assert run.review_task.priority.value == "high"  # type: ignore[union-attr]


def test_cross_view_conflict_is_not_hidden_by_high_model_confidence(
    tmp_path: Path,
) -> None:
    manifest = _curated_generic(tmp_path)
    views = ["camera.head.rgb", "camera.left_hand.rgb", "camera.right_hand.rgb"]
    model = SequenceVlm([_annotation(views, ["success", "failure", "success"])])

    _, _, runs = AgentService(_config(), model).run(manifest, tmp_path / "agent")
    run = runs[0]
    reasons = {reason.code for reason in run.review_task.reasons}  # type: ignore[union-attr]

    assert run.validation is not None
    assert run.validation.view_consistency_score == 2 / 3
    assert run.validation.composite_confidence <= _config().confidence.cross_view_conflict_cap
    assert "CROSS_VIEW_CONFLICT" in reasons


def test_invalid_model_output_is_retried_once(tmp_path: Path) -> None:
    manifest = _curated_lerobot(tmp_path)
    model = SequenceVlm(
        [
            "not valid json",
            _annotation(["observation.images.head"]),
        ]
    )

    _, _, runs = AgentService(_config(), model).run(manifest, tmp_path / "agent")

    assert model.calls == 2
    assert runs[0].model_invocation is not None
    assert runs[0].model_invocation.attempt_count == 2
    assert runs[0].proposal is not None


def test_native_engine_remains_available_as_v1_baseline(tmp_path: Path) -> None:
    manifest = _curated_lerobot(tmp_path)
    model = SequenceVlm([_annotation(["observation.images.head"])])

    _, _, runs = AgentService(_config(), model, engine="native").run(
        manifest,
        tmp_path / "agent",
    )

    assert runs[0].orchestration_engine == "native"
    assert runs[0].checkpoint_uri is None
    assert not (tmp_path / "agent" / "agent_checkpoints.sqlite").exists()
