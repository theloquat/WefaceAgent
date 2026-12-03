"""Dataset-level Agent execution, checkpoints and artifact persistence."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from edca.agent.config import AgentConfig
from edca.agent.graph_workflow import LangGraphSemanticCurationAgent
from edca.agent.models import AgentDatasetSummary, AgentRun, AgentRunStatus
from edca.agent.tools import write_json
from edca.agent.vlm import VisionLanguageModel
from edca.agent.workflow import SemanticCurationAgent
from edca.domain import DatasetManifest, SemanticAssessmentRef
from edca.errors import AgentError


def _write_summary(path: Path, summary: AgentDatasetSummary) -> None:
    route_rows = (
        "\n".join(f"| `{route}` | {count} |" for route, count in sorted(summary.routes.items()))
        or "| — | 0 |"
    )
    run_rows = "\n".join(
        f"| `{episode_id}` | `{uri}` |" for episode_id, uri in summary.runs.items()
    )
    content = f"""# Agent summary: {summary.dataset_id}

- Episodes: {summary.episode_count}
- Orchestration engine: `{summary.orchestration_engine}`
- Pre-annotated: {summary.preannotated_count}
- Awaiting review: {summary.review_count}
- QC blocked: {summary.qc_blocked_count}
- Failed: {summary.failed_count}
- Adaptive evidence Episodes: {summary.adaptive_episode_count}
- VLM calls: {summary.model_call_count}
- View-verifier calls: {summary.verification_call_count}
- Evidence-tool calls: {summary.evidence_tool_call_count}

## Routes

| Route | Count |
| --- | ---: |
{route_rows}

## Runs

| Episode | Agent run |
| --- | --- |
{run_rows}

Pre-annotations are model proposals, not approved ground truth. C2 is granted only
after the stage-four human review workflow.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


class AgentService:
    def __init__(
        self,
        config: AgentConfig,
        model: VisionLanguageModel,
        *,
        engine: str = "langgraph",
    ) -> None:
        if engine not in {"langgraph", "native"}:
            raise AgentError(f"unsupported Agent engine '{engine}'")
        self.config = config
        self.engine = engine
        self.native_agent = SemanticCurationAgent(config, model)
        self.graph_agent = LangGraphSemanticCurationAgent(config, model)

    def run(
        self,
        manifest_path: Path,
        output: Path,
        *,
        episode_ids: set[str] | None = None,
    ) -> tuple[DatasetManifest, AgentDatasetSummary, list[AgentRun]]:
        manifest_path = manifest_path.expanduser().resolve()
        output = output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        try:
            manifest = DatasetManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise AgentError(f"cannot load curated manifest '{manifest_path}': {exc}") from exc

        selected = [
            episode
            for episode in manifest.episodes
            if episode_ids is None or episode.episode_id in episode_ids
        ]
        if episode_ids is not None:
            found = {episode.episode_id for episode in selected}
            missing = episode_ids - found
            if missing:
                raise AgentError(f"Episode IDs not found in manifest: {sorted(missing)}")

        checkpoint_db = output / "agent_checkpoints.sqlite"
        checkpoint_context = (
            SqliteSaver.from_conn_string(str(checkpoint_db))
            if self.engine == "langgraph"
            else nullcontext(None)
        )
        runs: list[AgentRun] = []
        run_uris: dict[str, str] = {}
        with checkpoint_context as graph_checkpointer:
            for episode in selected:
                episode_output = output / "episodes" / episode.episode_id
                checkpoint_path = episode_output / "agent_run.checkpoint.json"

                def checkpoint(run: AgentRun, target: Path = checkpoint_path) -> None:
                    write_json(target, run.model_dump(mode="json"))

                if self.engine == "langgraph":
                    if graph_checkpointer is None:
                        raise AgentError("LangGraph checkpointer was not initialized")
                    run = self.graph_agent.run(
                        episode,
                        source_manifest_uri=str(manifest_path),
                        output=episode_output,
                        checkpointer=graph_checkpointer,
                        checkpoint_uri=str(checkpoint_db.resolve()),
                    )
                else:
                    run = self.native_agent.run(
                        episode,
                        source_manifest_uri=str(manifest_path),
                        output=episode_output,
                        checkpoint=checkpoint,
                    )
                run_path = episode_output / "agent_run.json"
                run_uri = str(run_path.resolve())
                if run.review_task is not None:
                    run.review_task.agent_run_uri = run_uri
                    review_path = episode_output / "review_task.json"
                    write_json(review_path, run.review_task.model_dump(mode="json"))
                    review_uri = str(review_path.resolve())
                else:
                    review_uri = None
                write_json(run_path, run.model_dump(mode="json"))
                checkpoint_path.unlink(missing_ok=True)
                proposal_uri = (
                    str((episode_output / "preannotation.json").resolve())
                    if run.proposal is not None
                    else None
                )
                episode.schema_version = "1.0.0"
                episode.semantic = SemanticAssessmentRef(
                    status=run.status.value,
                    proposal_uri=proposal_uri,
                    review_task_uri=review_uri,
                    agent_run_uri=run_uri,
                    confidence=(run.validation.composite_confidence if run.validation else None),
                )
                episode.artifacts["agent_run"] = run_uri
                if proposal_uri:
                    episode.artifacts["semantic_preannotation"] = proposal_uri
                if review_uri:
                    episode.artifacts["review_task"] = review_uri
                episode.provenance.transformations.append(
                    {
                        "operation": "semantic_preannotation_agent",
                        "agent_id": self.config.agent_id,
                        "agent_version": self.config.version,
                        "run_id": run.run_id,
                        "route": run.route.value if run.route else None,
                        "orchestration_engine": run.orchestration_engine,
                        "raw_files_modified": False,
                    }
                )
                runs.append(run)
                run_uris[episode.episode_id] = run_uri

        manifest.manifest_version = "1.0.0"
        routes = Counter(run.route.value for run in runs if run.route is not None)
        summary = AgentDatasetSummary(
            dataset_id=manifest.dataset_id,
            orchestration_engine=self.engine,
            episode_count=len(runs),
            preannotated_count=sum(run.proposal is not None for run in runs),
            review_count=sum(run.review_task is not None for run in runs),
            qc_blocked_count=sum(run.status == AgentRunStatus.QC_BLOCKED for run in runs),
            failed_count=sum(run.status == AgentRunStatus.FAILED for run in runs),
            adaptive_episode_count=sum(bool(run.adaptive_evidence) for run in runs),
            model_call_count=sum(
                (
                    sum(item.attempt_count for item in run.model_invocations)
                    if run.model_invocations
                    else (run.model_invocation.attempt_count if run.model_invocation else 0)
                )
                for run in runs
            ),
            verification_call_count=sum(
                item.attempt_count
                for run in runs
                for item in run.model_invocations
                if item.request_kind == "view_verification"
            ),
            evidence_tool_call_count=sum(len(run.evidence_tool_calls) for run in runs),
            routes=dict(sorted(routes.items())),
            runs=run_uris,
        )
        try:
            write_json(output / "agent_manifest.json", manifest.model_dump(mode="json"))
            write_json(output / "agent_summary.json", summary.model_dump(mode="json"))
            _write_summary(output / "agent_summary.md", summary)
        except OSError as exc:
            raise AgentError(f"cannot persist Agent output to '{output}': {exc}") from exc
        return manifest, summary, runs
