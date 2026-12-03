"""Run the current synthetic EDCA pipeline and write an auditable acceptance report."""

from __future__ import annotations

import argparse
from pathlib import Path

from edca.agent import AgentConfig, AgentService, ReplayVlmClient
from edca.agent.tools import write_json
from edca.evaluation import evaluate_agent_trajectories, evaluate_semantics
from edca.export import EdcaBundleExporter, LeRobotV3Exporter
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.quality import QualityRuleSet, QualityService
from edca.review import ReviewAction, ReviewService


def _pipeline(
    project: Path,
    output: Path,
    *,
    source_name: str,
    profile_name: str,
) -> tuple[Path, Path, str]:
    source = project / "samples" / source_name
    profile = project / "configs" / "profiles" / profile_name
    ingestion = IngestionService()
    manifest = ingestion.ingest(source, YamlDatasetProfile.load(profile))
    manifest_path = ingestion.write_manifest(manifest, output / "ingest")
    QualityService(QualityRuleSet.load(project / "configs" / "quality_rules.yaml")).run(
        manifest_path,
        output / "quality",
    )
    agent_manifest, _, _ = AgentService(
        AgentConfig.load(project / "configs" / "agent.yaml"),
        ReplayVlmClient(project / "configs" / "replay_vlm_responses.json"),
    ).run(
        output / "quality" / "curated_manifest.json",
        output / "agent",
    )
    episode_id = agent_manifest.episodes[0].episode_id
    ReviewService(
        output / "agent" / "agent_manifest.json",
        output / "review",
        AgentConfig.load(project / "configs" / "agent.yaml"),
    ).submit(
        episode_id,
        action=ReviewAction.APPROVE,
        reviewer="synthetic-demo-auto-approval",
        comment="Fixture-only acceptance run; not a real human semantic judgment.",
    )
    return (
        output / "review" / "reviewed_manifest.json",
        output / "agent" / "agent_manifest.json",
        episode_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/v1_demo"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"target is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    generic_reviewed, generic_agent_manifest, generic_id = _pipeline(
        project,
        output / "generic",
        source_name="generic_multiview",
        profile_name="generic_multiview.yaml",
    )
    lerobot_reviewed, lerobot_agent_manifest, lerobot_id = _pipeline(
        project,
        output / "lerobot",
        source_name="lerobot_v3",
        profile_name="lerobot_standard_v3.yaml",
    )

    generic_bundle_report, generic_bundle = EdcaBundleExporter().export(
        generic_reviewed,
        output / "generic_bundle",
    )
    generic_lerobot_report, _ = LeRobotV3Exporter().export(
        generic_reviewed,
        output / "generic_lerobot_rejection",
    )
    lerobot_report, lerobot_summary = LeRobotV3Exporter().export(
        lerobot_reviewed,
        output / "lerobot_export",
    )

    ingestion = IngestionService()
    roundtrip_manifest = ingestion.ingest(
        output / "lerobot_export",
        YamlDatasetProfile.load(project / "configs" / "profiles" / "lerobot_standard_v3.yaml"),
    )
    roundtrip_path = ingestion.write_manifest(
        roundtrip_manifest,
        output / "lerobot_roundtrip" / "ingest",
    )
    _, roundtrip_quality = QualityService(
        QualityRuleSet.load(project / "configs" / "quality_rules.yaml")
    ).run(
        roundtrip_path,
        output / "lerobot_roundtrip" / "quality",
    )
    semantic_metrics = evaluate_semantics(
        project / "configs" / "semantic_eval_cases.yaml",
        output / "semantic_evaluation",
    )
    config = AgentConfig.load(project / "configs" / "agent.yaml")
    generic_trajectory = evaluate_agent_trajectories(
        generic_agent_manifest,
        config,
        output / "generic_trajectory_evaluation",
    )
    lerobot_trajectory = evaluate_agent_trajectories(
        lerobot_agent_manifest,
        config,
        output / "lerobot_trajectory_evaluation",
    )

    report = {
        "report_version": "1.2.0",
        "orchestration_engine": "langgraph",
        "fixture_only": True,
        "generic_episode_id": generic_id,
        "lerobot_episode_id": lerobot_id,
        "generic_bundle_eligible": generic_bundle_report.eligible,
        "generic_bundle_created": generic_bundle is not None,
        "generic_lerobot_correctly_rejected": not generic_lerobot_report.eligible,
        "lerobot_export_eligible": lerobot_report.eligible,
        "lerobot_roundtrip_valid": bool(lerobot_summary and lerobot_summary.roundtrip_valid),
        "lerobot_roundtrip_qc_passed": (
            roundtrip_quality.passed_count == 1 and roundtrip_quality.blocked_count == 0
        ),
        "semantic_metric_suite_fixture_only": semantic_metrics.fixture_only,
        "agent_budget_compliant": (
            generic_trajectory.budget_compliance_rate == 1
            and lerobot_trajectory.budget_compliance_rate == 1
        ),
        "agent_tool_policy_compliant": (
            generic_trajectory.tool_policy_compliance_rate == 1
            and lerobot_trajectory.tool_policy_compliance_rate == 1
        ),
        "normal_fixture_model_calls": (
            generic_trajectory.total_model_calls + lerobot_trajectory.total_model_calls
        ),
        "disclaimer": (
            "This synthetic acceptance report validates workflow behavior only. "
            "It is not evidence of real VLM accuracy, DM3 compatibility or production scale."
        ),
    }
    report["all_acceptance_checks_passed"] = all(
        value
        for key, value in report.items()
        if key
        in {
            "generic_bundle_eligible",
            "generic_bundle_created",
            "generic_lerobot_correctly_rejected",
            "lerobot_export_eligible",
            "lerobot_roundtrip_valid",
            "lerobot_roundtrip_qc_passed",
            "semantic_metric_suite_fixture_only",
            "agent_budget_compliant",
            "agent_tool_policy_compliant",
        }
    )
    write_json(output / "v1_2_acceptance_report.json", report)
    print(f"EDCA core synthetic acceptance completed -> {output}")


if __name__ == "__main__":
    main()
