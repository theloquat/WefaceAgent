from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import urlencode

import pytest

from edca.agent import AgentConfig, AgentRun, AgentRunStatus, AgentService, ReplayVlmClient
from edca.agent.models import ReanalysisErrorType, ReanalysisFeedback, TimeInterval
from edca.evaluation import evaluate_agent_trajectories, evaluate_semantics
from edca.export import EdcaBundleExporter, LeRobotV3Exporter
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.ingest.readers import LeRobotV3Reader
from edca.quality import QualityRuleSet, QualityService
from edca.review import (
    ReviewAction,
    ReviewService,
    ReviewWebApplication,
    render_review_page,
)


def _agent_manifest(root: Path, source_type: str) -> Path:
    if source_type == "generic":
        source = root / "generic_multiview"
        shutil.copytree("samples/generic_multiview", source)
        profile = Path("configs/profiles/generic_multiview.yaml")
    else:
        source = root / "lerobot_v3"
        shutil.copytree("samples/lerobot_v3", source)
        profile = Path("configs/profiles/lerobot_standard_v3.yaml")
    ingestion = IngestionService()
    manifest = ingestion.ingest(source, YamlDatasetProfile.load(profile))
    manifest_path = ingestion.write_manifest(manifest, root / "manifest")
    QualityService(QualityRuleSet.load(Path("configs/quality_rules.yaml"))).run(
        manifest_path,
        root / "quality",
    )
    AgentService(
        AgentConfig.load(Path("configs/agent.yaml")),
        ReplayVlmClient(Path("configs/replay_vlm_responses.json")),
    ).run(
        root / "quality" / "curated_manifest.json",
        root / "agent",
    )
    return root / "agent" / "agent_manifest.json"


def _approve(agent_manifest: Path, output: Path) -> Path:
    manifest = json.loads(agent_manifest.read_text(encoding="utf-8"))
    episode_id = manifest["episodes"][0]["episode_id"]
    ReviewService(
        agent_manifest,
        output,
        AgentConfig.load(Path("configs/agent.yaml")),
    ).submit(
        episode_id,
        action=ReviewAction.APPROVE,
        reviewer="test-reviewer",
    )
    return output / "reviewed_manifest.json"


def test_review_ui_approval_persists_edits_diff_and_c2(tmp_path: Path) -> None:
    agent_manifest = _agent_manifest(tmp_path, "generic")
    service = ReviewService(
        agent_manifest,
        tmp_path / "review",
        AgentConfig.load(Path("configs/agent.yaml")),
    )
    queue = service.queue()
    original = queue[0].proposal
    assert original is not None
    edited = original.model_copy(update={"task_description": "human corrected task"})
    application = ReviewWebApplication(service)

    page = render_review_page(queue)
    result = application.submit(
        urlencode(
            {
                "episode_id": queue[0].episode_id,
                "reviewer": "alice",
                "comment": "corrected task wording",
                "action": "approve",
                "annotation_json": edited.model_dump_json(),
            }
        ).encode()
    )
    reviewed = json.loads(
        (tmp_path / "review" / "reviewed_manifest.json").read_text(encoding="utf-8")
    )
    record_path = Path(reviewed["episodes"][0]["semantic"]["review_record_uri"])
    record = json.loads(record_path.read_text(encoding="utf-8"))

    assert "Approve / save edits" in page
    assert "/artifact?path=" in page
    assert result.startswith("Saved approve")
    assert reviewed["episodes"][0]["capability"]["level"] == "C2_SEMANTIC_READY"
    assert reviewed["episodes"][0]["capability"]["gates"]["semantic_ready"] == "pass"
    assert {change["path"] for change in record["changes"]} == {"$.task_description"}
    assert original.task_description != edited.task_description
    run = AgentRun.model_validate_json(
        Path(reviewed["episodes"][0]["semantic"]["agent_run_uri"]).read_text(encoding="utf-8")
    )
    assert run.status == AgentRunStatus.REVIEW_APPROVED
    assert run.trace[-1].tool == "human_review"
    assert run.trace[-1].input_summary["reviewer"] == "alice"


def test_reject_and_reanalysis_never_grant_c2(tmp_path: Path) -> None:
    agent_manifest = _agent_manifest(tmp_path / "reject_case", "generic")
    config = AgentConfig.load(Path("configs/agent.yaml"))
    service = ReviewService(agent_manifest, tmp_path / "review", config)
    episode_id = service.queue()[0].episode_id

    rejected, _ = service.submit(
        episode_id,
        action=ReviewAction.REJECT,
        reviewer="bob",
        comment="task is not visible",
    )
    reanalysis_manifest = _agent_manifest(tmp_path / "reanalyze_case", "generic")
    reanalysis_service = ReviewService(
        reanalysis_manifest,
        tmp_path / "reanalyze_review",
        config,
        model=ReplayVlmClient(Path("configs/replay_vlm_responses.json")),
    )
    reanalysis_episode = reanalysis_service.queue()[0].episode_id
    reanalysis, record = reanalysis_service.submit(
        reanalysis_episode,
        action=ReviewAction.REANALYZE,
        reviewer="bob",
        reanalysis_feedback=ReanalysisFeedback(
            error_types=[ReanalysisErrorType.PHASE_BOUNDARY],
            target_views=["camera.head.rgb"],
            interval=TimeInterval(start_seconds=0.4, end_seconds=1.0),
            comment="grasp boundary is too early",
        ),
    )

    assert rejected.episodes[0].capability.level.value == "C1_QUALITY_CHECKED"
    assert rejected.episodes[0].capability.gates["semantic_ready"].value == "blocked"
    assert reanalysis.episodes[0].capability.level.value == "C1_QUALITY_CHECKED"
    assert reanalysis.episodes[0].semantic.status == "awaiting_review"
    assert record.reanalysis_feedback is not None
    rerun = AgentRun.model_validate_json(
        Path(reanalysis.episodes[0].semantic.agent_run_uri).read_text(encoding="utf-8")
    )
    assert rerun.evidence_round == 1
    assert rerun.status == AgentRunStatus.AWAITING_REVIEW
    assert rerun.reanalysis_feedback[0].target_views == ["camera.head.rgb"]


def test_edca_bundle_is_self_contained_and_checksum_tracked(tmp_path: Path) -> None:
    reviewed = _approve(
        _agent_manifest(tmp_path / "pipeline", "generic"),
        tmp_path / "review",
    )

    report, bundle = EdcaBundleExporter().export(reviewed, tmp_path / "bundle")

    assert report.eligible
    assert bundle is not None
    assert len(bundle.episodes) == 1
    episode_dir = tmp_path / "bundle" / bundle.episodes[0].directory
    assert (episode_dir / "annotation.json").is_file()
    assert (episode_dir / "quality_report.json").is_file()
    assert len(list((episode_dir / "streams").iterdir())) == 3
    relative, expected = next(iter(bundle.checksums_sha256.items()))
    observed = hashlib.sha256((tmp_path / "bundle" / relative).read_bytes()).hexdigest()
    assert observed == expected


def test_lerobot_export_rejects_video_only_but_roundtrips_control_data(
    tmp_path: Path,
) -> None:
    generic_reviewed = _approve(
        _agent_manifest(tmp_path / "generic_pipeline", "generic"),
        tmp_path / "generic_review",
    )
    rejected, no_summary = LeRobotV3Exporter().export(
        generic_reviewed,
        tmp_path / "generic_lerobot",
    )
    failed = {check.check_id for check in rejected.checks if not check.passed}

    lerobot_reviewed = _approve(
        _agent_manifest(tmp_path / "lerobot_pipeline", "lerobot"),
        tmp_path / "lerobot_review",
    )
    accepted, summary = LeRobotV3Exporter().export(
        lerobot_reviewed,
        tmp_path / "lerobot_export",
    )

    assert not rejected.eligible
    assert no_summary is None
    assert any(item.endswith("required_modalities") for item in failed)
    assert any(item.endswith("source_semantics") for item in failed)
    assert accepted.eligible
    assert summary is not None
    assert summary.roundtrip_valid
    assert LeRobotV3Reader().can_read(tmp_path / "lerobot_export")
    assert (tmp_path / "lerobot_export" / "meta" / "edca_annotations.jsonl").is_file()


def test_semantic_metrics_are_computed_and_marked_fixture_only(tmp_path: Path) -> None:
    report = evaluate_semantics(
        Path("configs/semantic_eval_cases.yaml"),
        tmp_path / "evaluation",
    )

    assert report.fixture_only
    assert report.case_count == 2
    assert report.outcome_accuracy == 0.5
    assert report.object_f1 == pytest.approx(5 / 6)
    assert report.segment_f1 == 1.0
    assert report.mean_temporal_iou == pytest.approx(0.8392857142857143)


def test_agent_trajectory_evaluation_checks_budget_and_checkpoint(tmp_path: Path) -> None:
    agent_manifest = _agent_manifest(tmp_path, "generic")

    report = evaluate_agent_trajectories(
        agent_manifest,
        AgentConfig.load(Path("configs/agent.yaml")),
        tmp_path / "trajectory_eval",
    )

    assert report.case_count == 1
    assert report.workflow_completion_rate == 1
    assert report.budget_compliance_rate == 1
    assert report.tool_policy_compliance_rate == 1
    assert report.checkpoint_recoverability_rate == 1
    assert report.total_model_calls == 1
    assert (tmp_path / "trajectory_eval" / "agent_trajectory_evaluation.json").is_file()
