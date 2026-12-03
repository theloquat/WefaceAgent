"""Audited human review with immutable proposals and C1 -> C2 gating."""

from __future__ import annotations

import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from edca.agent import AgentConfig, AgentRun, ReviewTask, SemanticAnnotation
from edca.agent.graph_workflow import resume_human_review
from edca.agent.models import AgentRunStatus, ReanalysisFeedback
from edca.agent.tools import inspect_episode, validate_annotation, write_json
from edca.agent.vlm import VisionLanguageModel
from edca.domain import CapabilityLevel, DatasetManifest, GateStatus
from edca.errors import AgentError, ReviewError
from edca.review.models import (
    FieldChange,
    ReviewAction,
    ReviewQueueItem,
    ReviewRecord,
    ReviewWorkspaceSummary,
)


def _changes(before: Any, after: Any, path: str = "$") -> list[FieldChange]:
    if isinstance(before, dict) and isinstance(after, dict):
        result: list[FieldChange] = []
        for key in sorted(set(before) | set(after)):
            child = f"{path}.{key}"
            if key not in before:
                result.append(FieldChange(path=child, before=None, after=after[key]))
            elif key not in after:
                result.append(FieldChange(path=child, before=before[key], after=None))
            else:
                result.extend(_changes(before[key], after[key], child))
        return result
    if isinstance(before, list) and isinstance(after, list):
        result = []
        for index in range(max(len(before), len(after))):
            child = f"{path}[{index}]"
            if index >= len(before):
                result.append(FieldChange(path=child, before=None, after=after[index]))
            elif index >= len(after):
                result.append(FieldChange(path=child, before=before[index], after=None))
            else:
                result.extend(_changes(before[index], after[index], child))
        return result
    return [] if before == after else [FieldChange(path=path, before=before, after=after)]


class ReviewService:
    def __init__(
        self,
        agent_manifest_path: Path,
        output: Path,
        config: AgentConfig,
        model: VisionLanguageModel | None = None,
    ) -> None:
        self.agent_manifest_path = agent_manifest_path.expanduser().resolve()
        self.output = output.expanduser().resolve()
        self.config = config
        self.model = model
        self.reviewed_manifest_path = self.output / "reviewed_manifest.json"

    def _load_manifest(self) -> DatasetManifest:
        source = (
            self.reviewed_manifest_path
            if self.reviewed_manifest_path.is_file()
            else self.agent_manifest_path
        )
        try:
            return DatasetManifest.model_validate_json(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ReviewError(f"cannot load review manifest '{source}': {exc}") from exc

    @staticmethod
    def _episode(manifest: DatasetManifest, episode_id: str):
        episode = next(
            (item for item in manifest.episodes if item.episode_id == episode_id),
            None,
        )
        if episode is None:
            raise ReviewError(f"Episode '{episode_id}' was not found")
        if episode.semantic is None:
            raise ReviewError(f"Episode '{episode_id}' has no Agent semantic assessment")
        return episode

    @staticmethod
    def _proposal(episode) -> SemanticAnnotation | None:
        uri = episode.semantic.proposal_uri
        if not uri:
            return None
        try:
            return SemanticAnnotation.model_validate_json(Path(uri).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ReviewError(f"cannot load proposal '{uri}': {exc}") from exc

    def _resume_graph_review(
        self,
        episode,
        record: ReviewRecord,
    ) -> AgentRun | None:
        run_uri = episode.semantic.agent_run_uri
        if not run_uri:
            return None
        run_path = Path(run_uri)
        try:
            run = AgentRun.model_validate_json(run_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ReviewError(f"cannot load Agent run '{run_uri}': {exc}") from exc
        if (
            run.orchestration_engine != "langgraph"
            or not run.checkpoint_uri
            or not run.checkpoint_thread_id
            or run.status != AgentRunStatus.AWAITING_REVIEW
        ):
            return None
        try:
            with SqliteSaver.from_conn_string(run.checkpoint_uri) as checkpointer:
                resumed = resume_human_review(
                    config=self.config,
                    checkpointer=checkpointer,
                    thread_id=run.checkpoint_thread_id,
                    action=record.action.value,
                    reviewer=record.reviewer,
                    review_record_uri=record.review_record_uri,
                    comment=record.comment,
                    feedback=record.reanalysis_feedback,
                    model=self.model,
                )
            write_json(run_path, resumed.model_dump(mode="json"))
            return resumed
        except (AgentError, OSError, ValueError) as exc:
            raise ReviewError(f"cannot resume LangGraph review checkpoint: {exc}") from exc

    def submit(
        self,
        episode_id: str,
        *,
        action: ReviewAction,
        reviewer: str,
        annotation: SemanticAnnotation | None = None,
        comment: str | None = None,
        reanalysis_feedback: ReanalysisFeedback | None = None,
    ) -> tuple[DatasetManifest, ReviewRecord]:
        if not reviewer.strip():
            raise ReviewError("reviewer must not be empty")
        manifest = self._load_manifest()
        episode = self._episode(manifest, episode_id)
        proposal = self._proposal(episode)
        final_uri: str | None = None
        validation_valid: bool | None = None
        changes: list[FieldChange] = []
        if action == ReviewAction.REANALYZE and self.model is None:
            raise ReviewError(
                "reanalyze requires a configured VLM backend; approve and reject do not"
            )

        if action == ReviewAction.APPROVE:
            final = annotation or proposal
            if final is None:
                raise ReviewError("approve requires a valid proposal or edited annotation")
            validation = validate_annotation(
                final,
                inspect_episode(episode),
                self.config,
            )
            validation_valid = validation.valid
            if not validation.valid:
                raise ReviewError(
                    "edited annotation failed validation: " + "; ".join(validation.errors)
                )
            final_path = self.output / "approved_annotations" / f"{episode_id}.json"
            write_json(final_path, final.model_dump(mode="json"))
            final_uri = str(final_path.resolve())
            changes = _changes(
                proposal.model_dump(mode="json") if proposal else None,
                final.model_dump(mode="json"),
            )
            episode.capability.level = CapabilityLevel.C2_SEMANTIC_READY
            episode.capability.gates["semantic_ready"] = GateStatus.PASS
            episode.capability.missing_for_next_level = [
                "sensor alignment, coordinate frames and action semantics are not validated"
            ]
            episode.semantic.status = "approved"
            episode.semantic.final_annotation_uri = final_uri
        elif action == ReviewAction.REJECT:
            episode.capability.level = CapabilityLevel.C1_QUALITY_CHECKED
            episode.capability.gates["semantic_ready"] = GateStatus.BLOCKED
            episode.capability.missing_for_next_level = [
                "semantic proposal was rejected by a human reviewer"
            ]
            episode.semantic.status = "rejected"
            episode.semantic.final_annotation_uri = None
        elif action == ReviewAction.REANALYZE:
            episode.capability.level = CapabilityLevel.C1_QUALITY_CHECKED
            episode.capability.gates["semantic_ready"] = GateStatus.PENDING
            episode.capability.missing_for_next_level = [
                "Agent reanalysis was requested by a human reviewer"
            ]
            episode.semantic.status = "reanalysis_requested"
            episode.semantic.final_annotation_uri = None
        else:
            raise ReviewError(f"unsupported review action '{action}'")

        record_id = f"review_record__{episode_id}__{uuid.uuid4().hex[:10]}"
        record_path = self.output / "records" / episode_id / f"{record_id}.json"
        record = ReviewRecord(
            record_id=record_id,
            episode_id=episode_id,
            action=action,
            reviewer=reviewer.strip(),
            comment=comment,
            proposal_uri=episode.semantic.proposal_uri,
            final_annotation_uri=final_uri,
            review_record_uri=str(record_path.resolve()),
            validation_valid=validation_valid,
            changes=changes,
            reanalysis_feedback=(
                reanalysis_feedback or ReanalysisFeedback(comment=comment)
                if action == ReviewAction.REANALYZE
                else None
            ),
        )
        episode.schema_version = "1.0.0"
        episode.semantic.review_record_uri = record.review_record_uri
        episode.artifacts["review_record"] = record.review_record_uri
        if final_uri:
            episode.artifacts["approved_annotation"] = final_uri
        episode.provenance.transformations.append(
            {
                "operation": "human_semantic_review",
                "record_id": record_id,
                "action": action.value,
                "reviewer": reviewer.strip(),
                "change_count": len(changes),
                "raw_files_modified": False,
            }
        )
        manifest.manifest_version = "1.0.0"
        try:
            write_json(record_path, record.model_dump(mode="json"))
            resumed = self._resume_graph_review(episode, record)
            if resumed is not None:
                if action == ReviewAction.REANALYZE:
                    episode.semantic.status = resumed.status.value
                    episode.capability.missing_for_next_level = [
                        "updated Agent proposal is awaiting human confirmation"
                    ]
                episode.semantic.confidence = (
                    resumed.validation.composite_confidence
                    if resumed.validation is not None
                    else None
                )
                if resumed.proposal is not None:
                    if episode.semantic.proposal_uri:
                        proposal_path = Path(episode.semantic.proposal_uri)
                        write_json(
                            proposal_path,
                            resumed.proposal.model_dump(mode="json"),
                        )
                if resumed.review_task is not None:
                    resumed.review_task.agent_run_uri = episode.semantic.agent_run_uri
                    review_path = Path(
                        episode.semantic.review_task_uri
                        or Path(episode.semantic.agent_run_uri).with_name("review_task.json")
                    )
                    write_json(review_path, resumed.review_task.model_dump(mode="json"))
                    episode.semantic.review_task_uri = str(review_path.resolve())
                    episode.artifacts["review_task"] = str(review_path.resolve())
            write_json(
                self.reviewed_manifest_path,
                manifest.model_dump(mode="json"),
            )
            self._write_summary(manifest)
        except OSError as exc:
            raise ReviewError(f"cannot persist review workspace: {exc}") from exc
        return manifest, record

    def queue(self) -> list[ReviewQueueItem]:
        manifest = self._load_manifest()
        result: list[ReviewQueueItem] = []
        for episode in manifest.episodes:
            if episode.semantic is None:
                continue
            proposal = self._proposal(episode)
            priority = None
            reasons: list[str] = []
            contact_sheets: dict[str, str] = {}
            available_views: list[str] = []
            evidence_round = 0
            if episode.semantic.review_task_uri:
                try:
                    task = ReviewTask.model_validate_json(
                        Path(episode.semantic.review_task_uri).read_text(encoding="utf-8")
                    )
                    priority = task.priority.value
                    reasons = [reason.code for reason in task.reasons]
                except (OSError, ValueError):
                    reasons = ["REVIEW_TASK_UNREADABLE"]
            try:
                run = AgentRun.model_validate_json(
                    Path(episode.semantic.agent_run_uri).read_text(encoding="utf-8")
                )
                if run.evidence:
                    contact_sheets = run.evidence.contact_sheets
                    available_views = sorted(run.evidence.contact_sheets)
                for index, bundle in enumerate(run.adaptive_evidence):
                    contact_sheets.update(
                        {
                            f"{view}.adaptive_r{bundle.evidence_round}_{index}": uri
                            for view, uri in bundle.contact_sheets.items()
                        }
                    )
                evidence_round = run.evidence_round
            except (OSError, ValueError):
                contact_sheets = {}
            result.append(
                ReviewQueueItem(
                    episode_id=episode.episode_id,
                    task_instruction=episode.task.instruction,
                    current_status=episode.semantic.status,
                    review_priority=priority,
                    review_reasons=reasons,
                    proposal=proposal,
                    proposal_uri=episode.semantic.proposal_uri,
                    contact_sheets=contact_sheets,
                    available_views=available_views,
                    evidence_round=evidence_round,
                    latest_record_uri=episode.semantic.review_record_uri,
                )
            )
        return result

    def _write_summary(self, manifest: DatasetManifest) -> ReviewWorkspaceSummary:
        statuses = Counter(
            episode.semantic.status for episode in manifest.episodes if episode.semantic is not None
        )
        records = {
            episode.episode_id: episode.semantic.review_record_uri
            for episode in manifest.episodes
            if episode.semantic is not None and episode.semantic.review_record_uri
        }
        summary = ReviewWorkspaceSummary(
            dataset_id=manifest.dataset_id,
            episode_count=sum(episode.semantic is not None for episode in manifest.episodes),
            pending_count=sum(
                status not in {"approved", "rejected", "reanalysis_requested"}
                for status in (
                    episode.semantic.status
                    for episode in manifest.episodes
                    if episode.semantic is not None
                )
            ),
            approved_count=statuses["approved"],
            rejected_count=statuses["rejected"],
            reanalysis_count=sum(
                transformation.get("operation") == "human_semantic_review"
                and transformation.get("action") == "reanalyze"
                for episode in manifest.episodes
                for transformation in episode.provenance.transformations
            ),
            records=records,
        )
        write_json(self.output / "review_summary.json", summary.model_dump(mode="json"))
        return summary
