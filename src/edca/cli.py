"""Command-line entry point for ingestion and deterministic quality workflows."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from edca import __version__
from edca.agent import (
    AgentConfig,
    AgentService,
    SemanticAnnotation,
)
from edca.agent.models import ReanalysisErrorType, ReanalysisFeedback, TimeInterval
from edca.errors import EdcaError
from edca.evaluation import evaluate_agent_trajectories, evaluate_semantics
from edca.export import EdcaBundleExporter, LeRobotV3Exporter
from edca.ingest import IngestionService
from edca.ingest.profiles import ProfileCatalog, YamlDatasetProfile
from edca.ingest.registry import builtin_registry
from edca.quality import QualityRuleSet, QualityService, evaluate
from edca.review import ReviewAction, ReviewService, serve_review_ui
from edca.runtime import build_vlm
from edca.workbench import ModelSettings, WorkbenchService, serve_workbench

app = typer.Typer(
    name="edca",
    no_args_is_help=True,
    help="Vendor-neutral embodied data ingestion and curation PoC.",
)
console = Console()


def _build_vlm(
    *,
    provider: str,
    responses: Path,
    model: str,
    ollama_url: str,
    model_base_url: str | None,
    structured_output_method: str,
):
    return build_vlm(
        provider=provider,
        responses=responses,
        model=model,
        ollama_url=ollama_url,
        model_base_url=model_base_url,
        structured_output_method=structured_output_method,
    )


def _version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show EDCA version.",
    ),
) -> None:
    del version


@app.command()
def readers() -> None:
    """List built-in physical format readers."""
    table = Table("Reader", "Purpose")
    purposes = {
        "generic_media": "Local episode directories containing video files",
        "lerobot_v3": "LeRobot v3 metadata, Parquet signals and video shards",
    }
    for reader_id in builtin_registry().list_ids():
        table.add_row(reader_id, purposes.get(reader_id, ""))
    console.print(table)


@app.command()
def profiles(
    directory: Path = typer.Option(
        Path("configs/profiles"),
        "--directory",
        exists=True,
        file_okay=False,
        help="Directory containing YAML profiles.",
    ),
) -> None:
    """List declarative vendor/dataset profiles."""
    catalog = ProfileCatalog.from_directory(directory)
    table = Table("Profile", "Version", "Reader", "Description")
    for profile in catalog.list():
        definition = profile.definition
        table.add_row(
            profile.profile_id,
            profile.version,
            profile.reader_id,
            definition.description,
        )
    console.print(table)


@app.command()
def detect(source: Path = typer.Argument(..., exists=True)) -> None:
    """Detect only the physical format; semantic mapping still needs a profile."""
    try:
        reader_id = IngestionService().detect(source)
    except EdcaError as exc:
        console.print(f"[red]Detection failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(reader_id)


@app.command()
def inspect(
    source: Path = typer.Argument(..., exists=True),
    profile: Path = typer.Option(
        ..., "--profile", exists=True, dir_okay=False, help="YAML dataset profile."
    ),
    reader: str | None = typer.Option(None, "--reader"),
    as_json: bool = typer.Option(False, "--json", help="Emit full JSON manifest."),
) -> None:
    """Normalize without writing output files or hashing large source files."""
    try:
        manifest = IngestionService().ingest(
            source,
            YamlDatasetProfile.load(profile),
            reader_id=reader,
            checksums=False,
        )
    except EdcaError as exc:
        console.print(f"[red]Inspection failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if as_json:
        console.print_json(json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False))
        return

    table = Table("Episode", "Streams", "Task", "Capability", "Issues")
    for episode in manifest.episodes:
        table.add_row(
            episode.episode_id,
            str(len(episode.streams)),
            episode.task.instruction or "<missing>",
            episode.capability.level.value,
            str(len(episode.issues)),
        )
    console.print(
        f"Reader: {manifest.reader.tool_id}@{manifest.reader.version} | "
        f"Profile: {manifest.profile.tool_id}@{manifest.profile.version}"
    )
    console.print(table)


@app.command("import")
def import_data(
    source: Path = typer.Argument(..., exists=True),
    profile: Path = typer.Option(
        ..., "--profile", exists=True, dir_okay=False, help="YAML dataset profile."
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    reader: str | None = typer.Option(None, "--reader"),
    skip_checksums: bool = typer.Option(
        False,
        "--skip-checksums",
        help="Skip SHA-256 for a fast exploratory import.",
    ),
) -> None:
    """Import source metadata into immutable, traceable canonical manifests."""
    service = IngestionService()
    try:
        manifest = service.ingest(
            source,
            YamlDatasetProfile.load(profile),
            reader_id=reader,
            checksums=not skip_checksums,
        )
        manifest_path = service.write_manifest(manifest, output)
    except EdcaError as exc:
        console.print(f"[red]Import failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(f"[green]Imported {manifest.episode_count} episode(s)[/green] -> {manifest_path}")


@app.command()
def qc(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-one dataset_manifest.json.",
    ),
    rules: Path = typer.Option(
        Path("configs/quality_rules.yaml"),
        "--rules",
        exists=True,
        dir_okay=False,
        help="Versioned deterministic quality rules.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
) -> None:
    """Run explainable media/signal checks and apply the C0 -> C1 gate."""
    try:
        rule_set = QualityRuleSet.load(rules)
        _, summary = QualityService(rule_set).run(manifest, output)
    except EdcaError as exc:
        console.print(f"[red]Quality check failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    table = Table("Episodes", "Pass", "Warning", "Blocked", "Rule set")
    table.add_row(
        str(summary.episode_count),
        str(summary.passed_count),
        str(summary.warning_count),
        str(summary.blocked_count),
        f"{summary.rule_set_id}@{summary.rule_set_version}",
    )
    console.print(table)
    console.print(f"[green]Quality artifacts written[/green] -> {output.resolve()}")
    if summary.blocked_count:
        raise typer.Exit(code=3)


@app.command("eval-qc")
def eval_qc(
    suite: Path = typer.Option(
        Path("configs/qc_eval_cases.yaml"),
        "--suite",
        exists=True,
        dir_okay=False,
        help="Injected-anomaly evaluation cases.",
    ),
    rules: Path = typer.Option(
        Path("configs/quality_rules.yaml"),
        "--rules",
        exists=True,
        dir_okay=False,
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
) -> None:
    """Measure issue-code Precision/Recall on generated anomaly cases."""
    try:
        result = evaluate(suite, QualityRuleSet.load(rules), output.resolve())
    except EdcaError as exc:
        console.print(f"[red]QC evaluation failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(
        f"Cases: {result.case_count} | "
        f"Precision: {result.precision:.3f} | Recall: {result.recall:.3f}"
    )
    console.print(f"[green]Evaluation written[/green] -> {(output / 'evaluation.json').resolve()}")


@app.command()
def curate(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-two curated_manifest.json.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    config: Path = typer.Option(
        Path("configs/agent.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
    provider: str = typer.Option(
        "replay",
        "--provider",
        help=(
            "Model backend: replay, ollama, or a LangChain provider name "
            "such as openai after installing its integration package."
        ),
    ),
    responses: Path = typer.Option(
        Path("configs/replay_vlm_responses.json"),
        "--responses",
        exists=True,
        dir_okay=False,
        help="Recorded responses used only by the replay provider.",
    ),
    model: str = typer.Option(
        "qwen2.5vl:3b",
        "--model",
        help="Vision model name understood by the selected LangChain provider.",
    ),
    ollama_url: str = typer.Option("http://127.0.0.1:11434", "--ollama-url"),
    model_base_url: str | None = typer.Option(
        None,
        "--model-base-url",
        help="Optional OpenAI-compatible or provider-specific API base URL.",
    ),
    structured_output_method: str = typer.Option(
        "json_schema",
        "--structured-output-method",
        help="LangChain structured output mode: json_schema, function_calling, or json_mode.",
    ),
    engine: str = typer.Option(
        "langgraph",
        "--engine",
        help="Agent orchestration engine: langgraph (v1.1 default) or native (v1 baseline).",
    ),
    episode: list[str] | None = typer.Option(None, "--episode"),
) -> None:
    """Run semantic pre-annotation Agent on quality-checked Episodes."""
    try:
        agent_config = AgentConfig.load(config)
        vlm = _build_vlm(
            provider=provider,
            responses=responses,
            model=model,
            ollama_url=ollama_url,
            model_base_url=model_base_url,
            structured_output_method=structured_output_method,
        )
        _, summary, _ = AgentService(agent_config, vlm, engine=engine).run(
            manifest,
            output,
            episode_ids=set(episode) if episode else None,
        )
    except EdcaError as exc:
        console.print(f"[red]Agent curation failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    table = Table("Episodes", "Pre-annotated", "Review", "QC blocked", "Failed")
    table.add_row(
        str(summary.episode_count),
        str(summary.preannotated_count),
        str(summary.review_count),
        str(summary.qc_blocked_count),
        str(summary.failed_count),
    )
    console.print(table)
    console.print(f"[green]Agent artifacts written[/green] -> {output.resolve()}")
    if summary.failed_count:
        raise typer.Exit(code=4)


@app.command()
def review(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-three agent_manifest.json.",
    ),
    episode_id: str = typer.Argument(...),
    action: ReviewAction = typer.Option(..., "--action"),
    reviewer: str = typer.Option(..., "--reviewer"),
    output: Path = typer.Option(..., "--output", file_okay=False),
    annotation: Path | None = typer.Option(
        None,
        "--annotation",
        exists=True,
        dir_okay=False,
        help="Edited SemanticAnnotation JSON; approve uses the proposal if omitted.",
    ),
    comment: str | None = typer.Option(None, "--comment"),
    config: Path = typer.Option(
        Path("configs/agent.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
    error_type: list[ReanalysisErrorType] | None = typer.Option(
        None,
        "--error-type",
        help="Reanalysis error type; may be repeated.",
    ),
    target_view: list[str] | None = typer.Option(
        None,
        "--target-view",
        help="View to verify during reanalysis; may be repeated.",
    ),
    start_seconds: float | None = typer.Option(None, "--start-seconds", min=0),
    end_seconds: float | None = typer.Option(None, "--end-seconds", min=0),
    provider: str = typer.Option("replay", "--provider"),
    responses: Path = typer.Option(
        Path("configs/replay_vlm_responses.json"),
        "--responses",
        exists=True,
        dir_okay=False,
    ),
    model: str = typer.Option("qwen2.5vl:3b", "--model"),
    ollama_url: str = typer.Option("http://127.0.0.1:11434", "--ollama-url"),
    model_base_url: str | None = typer.Option(None, "--model-base-url"),
    structured_output_method: str = typer.Option(
        "json_schema",
        "--structured-output-method",
    ),
) -> None:
    """Approve, reject or request reanalysis while preserving an audited diff."""
    try:
        if (start_seconds is None) != (end_seconds is None):
            raise ValueError("--start-seconds and --end-seconds must be supplied together")
        feedback = (
            ReanalysisFeedback(
                error_types=error_type or [],
                target_views=target_view or [],
                interval=(
                    TimeInterval(
                        start_seconds=start_seconds,
                        end_seconds=end_seconds,
                    )
                    if start_seconds is not None and end_seconds is not None
                    else None
                ),
                comment=comment,
            )
            if action == ReviewAction.REANALYZE
            else None
        )
        vlm = (
            _build_vlm(
                provider=provider,
                responses=responses,
                model=model,
                ollama_url=ollama_url,
                model_base_url=model_base_url,
                structured_output_method=structured_output_method,
            )
            if action == ReviewAction.REANALYZE
            else None
        )
        edited = (
            SemanticAnnotation.model_validate_json(annotation.read_text(encoding="utf-8"))
            if annotation
            else None
        )
        reviewed_manifest, record = ReviewService(
            manifest,
            output,
            AgentConfig.load(config),
            model=vlm,
        ).submit(
            episode_id,
            action=action,
            reviewer=reviewer,
            annotation=edited,
            comment=comment,
            reanalysis_feedback=feedback,
        )
    except (EdcaError, ValueError, OSError) as exc:
        console.print(f"[red]Review failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    episode = next(item for item in reviewed_manifest.episodes if item.episode_id == episode_id)
    console.print(
        f"[green]Saved {record.action.value}[/green] | "
        f"changes={len(record.changes)} | capability={episode.capability.level.value}"
    )
    console.print(f"Reviewed manifest -> {(output / 'reviewed_manifest.json').resolve()}")


@app.command("review-ui")
def review_ui(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-three agent_manifest.json.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    config: Path = typer.Option(
        Path("configs/agent.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port", min=1, max=65535),
    provider: str = typer.Option("replay", "--provider"),
    responses: Path = typer.Option(
        Path("configs/replay_vlm_responses.json"),
        "--responses",
        exists=True,
        dir_okay=False,
    ),
    model: str = typer.Option("qwen2.5vl:3b", "--model"),
    ollama_url: str = typer.Option("http://127.0.0.1:11434", "--ollama-url"),
    model_base_url: str | None = typer.Option(None, "--model-base-url"),
    structured_output_method: str = typer.Option(
        "json_schema",
        "--structured-output-method",
    ),
) -> None:
    """Serve a localhost form for evidence viewing, editing and approval."""
    service = ReviewService(
        manifest,
        output,
        AgentConfig.load(config),
        model=_build_vlm(
            provider=provider,
            responses=responses,
            model=model,
            ollama_url=ollama_url,
            model_base_url=model_base_url,
            structured_output_method=structured_output_method,
        ),
    )
    console.print(f"Review UI: http://{host}:{port}  (Ctrl-C to stop)")
    serve_review_ui(service, host=host, port=port)


@app.command()
def workbench(
    workspace: Path = typer.Option(
        Path("data/workbench"),
        "--workspace",
        file_okay=False,
        help="Workbench state and batch artifact directory.",
    ),
    inbox: Path = typer.Option(
        Path("data/inbox"),
        "--inbox",
        file_okay=False,
        help="Read-only source directories exposed to non-technical users.",
    ),
    profiles_directory: Path = typer.Option(
        Path("configs/profiles"),
        "--profiles-directory",
        exists=True,
        file_okay=False,
    ),
    quality_rules: Path = typer.Option(
        Path("configs/quality_rules.yaml"),
        "--quality-rules",
        exists=True,
        dir_okay=False,
    ),
    config: Path = typer.Option(
        Path("configs/agent.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
    responses: Path = typer.Option(
        Path("configs/replay_vlm_responses.json"),
        "--responses",
        exists=True,
        dir_okay=False,
    ),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8787, "--port", min=1, max=65535),
    provider: str = typer.Option("replay", "--provider"),
    model: str = typer.Option("qwen2.5vl:3b", "--model"),
    ollama_url: str = typer.Option("http://127.0.0.1:11434", "--ollama-url"),
    model_base_url: str | None = typer.Option(None, "--model-base-url"),
    structured_output_method: str = typer.Option(
        "json_schema", "--structured-output-method"
    ),
) -> None:
    """Serve the complete localhost batch, review and export workbench."""

    try:
        settings = ModelSettings(
            provider=provider,
            model=model,
            ollama_url=ollama_url,
            model_base_url=model_base_url,
            structured_output_method=structured_output_method,
        )
        service = WorkbenchService(
            project_root=Path.cwd(),
            workspace=workspace,
            inbox=inbox,
            profiles_directory=profiles_directory,
            quality_rules=quality_rules,
            agent_config=config,
            replay_responses=responses,
            default_model_settings=settings,
        )
    except (EdcaError, ValueError, OSError) as exc:
        console.print(f"[red]Workbench initialization failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(f"EDCA Workbench: http://{host}:{port}  (Ctrl-C to stop)")
    console.print(f"Inbox: {service.inbox} | Workspace: {service.workspace}")
    serve_workbench(service, host=host, port=port)


@app.command("eval-agent")
def eval_agent(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Agent or reviewed manifest containing AgentRun references.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    config: Path = typer.Option(
        Path("configs/agent.yaml"),
        "--config",
        exists=True,
        dir_okay=False,
    ),
) -> None:
    """Evaluate Agent trajectory completion, budgets, policy and recovery metadata."""
    try:
        report = evaluate_agent_trajectories(
            manifest,
            AgentConfig.load(config),
            output,
        )
    except EdcaError as exc:
        console.print(f"[red]Agent trajectory evaluation failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    console.print(
        f"Cases: {report.case_count} | completion={report.workflow_completion_rate:.3f} | "
        f"budget={report.budget_compliance_rate:.3f} | "
        f"policy={report.tool_policy_compliance_rate:.3f}"
    )


def _print_export_rejection(checks) -> None:
    table = Table("Check", "Result", "Message")
    for check in checks:
        table.add_row(check.check_id, "PASS" if check.passed else "FAIL", check.message)
    console.print(table)


@app.command("export-bundle")
def export_bundle(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-four reviewed_manifest.json.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    episode: list[str] | None = typer.Option(None, "--episode"),
) -> None:
    """Export approved C2 Episodes as a self-contained EDCA Bundle."""
    try:
        report, bundle = EdcaBundleExporter().export(
            manifest,
            output,
            episode_ids=set(episode) if episode else None,
        )
    except EdcaError as exc:
        console.print(f"[red]Bundle export failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    if not report.eligible or bundle is None:
        _print_export_rejection(report.checks)
        raise typer.Exit(code=5)
    console.print(
        f"[green]Exported EDCA Bundle[/green] | "
        f"episodes={len(bundle.episodes)} -> {output.resolve()}"
    )


@app.command("export-lerobot")
def export_lerobot(
    manifest: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Stage-four reviewed_manifest.json.",
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
    episode: list[str] | None = typer.Option(None, "--episode"),
) -> None:
    """Preserve eligible source controls in LeRobot v3 plus semantic sidecar."""
    try:
        report, summary = LeRobotV3Exporter().export(
            manifest,
            output,
            episode_ids=set(episode) if episode else None,
        )
    except EdcaError as exc:
        console.print(f"[red]LeRobot export failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    if not report.eligible or summary is None:
        _print_export_rejection(report.checks)
        raise typer.Exit(code=5)
    console.print(
        f"[green]Exported LeRobot v3 preservation package[/green] | "
        f"episodes={summary.episode_count} | roundtrip={summary.roundtrip_valid} "
        f"-> {output.resolve()}"
    )


@app.command("eval-semantics")
def eval_semantics(
    suite: Path = typer.Option(
        Path("configs/semantic_eval_cases.yaml"),
        "--suite",
        exists=True,
        dir_okay=False,
    ),
    output: Path = typer.Option(..., "--output", file_okay=False),
) -> None:
    """Evaluate outcome, objects and temporal phases against supplied golden labels."""
    try:
        report = evaluate_semantics(suite, output)
    except EdcaError as exc:
        console.print(f"[red]Semantic evaluation failed:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    label = "fixture-only" if report.fixture_only else "measured dataset"
    console.print(
        f"Cases={report.case_count} ({label}) | "
        f"Outcome accuracy={report.outcome_accuracy:.3f} | "
        f"Object F1={report.object_f1:.3f} | "
        f"Segment F1={report.segment_f1:.3f} | "
        f"Mean tIoU={report.mean_temporal_iou:.3f}"
    )


if __name__ == "__main__":
    app()
