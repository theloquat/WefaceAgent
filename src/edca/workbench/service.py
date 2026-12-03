"""Application service behind the single-machine EDCA internal workbench."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edca.agent import AgentConfig, AgentService, SemanticAnnotation
from edca.agent.models import ReanalysisErrorType, ReanalysisFeedback, TimeInterval
from edca.agent.tools import write_json
from edca.domain import DatasetManifest, Modality
from edca.errors import EdcaError, WorkbenchError
from edca.export import EdcaBundleExporter, LeRobotV3Exporter
from edca.ingest import IngestionService
from edca.ingest.profiles import ProfileCatalog, YamlDatasetProfile
from edca.quality import QualityRuleSet, QualityService
from edca.review import ReviewAction, ReviewService
from edca.runtime import build_vlm
from edca.workbench.models import (
    BatchRecord,
    ExportRecord,
    ModelSettings,
    ProfileOption,
    SourceOption,
    WorkbenchEvent,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]+", "-", value).strip("-")
    return cleaned[:48] or "batch"


class WorkbenchService:
    """Coordinate existing EDCA services without duplicating domain logic.

    The workbench is intentionally single-machine and low-concurrency.  One
    background worker serializes media/model-heavy jobs while browser requests
    remain responsive.  Raw source files are always read-only.
    """

    def __init__(
        self,
        *,
        project_root: Path,
        workspace: Path,
        inbox: Path,
        profiles_directory: Path,
        quality_rules: Path,
        agent_config: Path,
        replay_responses: Path,
        default_model_settings: ModelSettings | None = None,
    ) -> None:
        self.project_root = project_root.expanduser().resolve()
        self.workspace = workspace.expanduser().resolve()
        self.inbox = inbox.expanduser().resolve()
        self.profiles_directory = profiles_directory.expanduser().resolve()
        self.quality_rules = quality_rules.expanduser().resolve()
        self.agent_config = agent_config.expanduser().resolve()
        self.replay_responses = replay_responses.expanduser().resolve()
        self.default_model_settings = default_model_settings or ModelSettings()
        self.batches_directory = self.workspace / "batches"
        self.batches_directory.mkdir(parents=True, exist_ok=True)
        self.inbox.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._preview_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edca-workbench")
        self._models: dict[str, Any] = {}
        self._recover_interrupted_jobs()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)

    # ------------------------------------------------------------------
    # Catalog and persistence
    # ------------------------------------------------------------------
    def _batch_directory(self, batch_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff_-]+", batch_id):
            raise WorkbenchError("invalid batch id")
        return self.batches_directory / batch_id

    def _record_path(self, batch_id: str) -> Path:
        return self._batch_directory(batch_id) / "batch.json"

    def _save(self, record: BatchRecord) -> BatchRecord:
        record.updated_at = _utcnow()
        write_json(self._record_path(record.batch_id), record.model_dump(mode="json"))
        return record

    def get_batch(self, batch_id: str) -> BatchRecord:
        path = self._record_path(batch_id)
        try:
            return BatchRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WorkbenchError(f"批次不存在：{batch_id}") from exc
        except (OSError, ValueError) as exc:
            raise WorkbenchError(f"无法读取批次状态：{exc}") from exc

    def list_batches(self) -> list[BatchRecord]:
        records: list[BatchRecord] = []
        for path in self.batches_directory.glob("*/batch.json"):
            try:
                records.append(BatchRecord.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(records, key=lambda item: item.created_at, reverse=True)

    def _recover_interrupted_jobs(self) -> None:
        for record in self.list_batches():
            if record.job_status != "running":
                continue
            record.job_status = "failed"
            record.active_operation = None
            record.error = "工作台上次退出时任务仍在运行，请新建批次后重试"
            record.status_message = record.error
            record.events.append(
                WorkbenchEvent(level="error", stage=record.stage, message=record.error)
            )
            self._save(record)

    def list_profiles(self) -> list[ProfileOption]:
        catalog = ProfileCatalog.from_directory(self.profiles_directory)
        return [
            ProfileOption(
                profile_id=profile.profile_id,
                version=profile.version,
                reader_id=profile.reader_id,
                description=profile.definition.description,
                path=str(profile.source_path),
            )
            for profile in catalog.list()
        ]

    def _candidate_directories(self) -> list[tuple[Path, str, str]]:
        result: list[tuple[Path, str, str]] = []
        samples = self.project_root / "samples"
        if samples.is_dir():
            result.extend(
                (path, "sample", path.name)
                for path in sorted(samples.iterdir())
                if path.is_dir()
            )

        inbox_children = [path for path in sorted(self.inbox.iterdir()) if path.is_dir()]
        if self.inbox.is_dir() and any(self.inbox.iterdir()):
            inbox_children.insert(0, self.inbox)
        for path in inbox_children[:100]:
            relative = path.relative_to(self.inbox).as_posix() if path != self.inbox else "."
            result.append((path, "inbox", relative))
        return result

    def list_sources(self) -> list[SourceOption]:
        service = IngestionService()
        sources: list[SourceOption] = []
        seen: set[str] = set()
        for path, origin, label in self._candidate_directories():
            try:
                reader_id = service.detect(path)
            except EdcaError:
                continue
            source_id = f"{origin}:{label}"
            resolved = str(path.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            sources.append(
                SourceOption(
                    source_id=source_id,
                    name=(f"内置样例 · {label}" if origin == "sample" else f"收件箱 · {label}"),
                    path=resolved,
                    origin=origin,
                    reader_id=reader_id,
                )
            )
        return sources

    def bootstrap(self) -> dict[str, Any]:
        batches = self.list_batches()
        return {
            "product": {"name": "EDCA Workbench", "version": "1.3.0-preview"},
            "workspace": str(self.workspace),
            "inbox": str(self.inbox),
            "sources": [item.model_dump(mode="json") for item in self.list_sources()],
            "profiles": [item.model_dump(mode="json") for item in self.list_profiles()],
            "default_model_settings": self.default_model_settings.model_dump(mode="json"),
            "batches": [item.model_dump(mode="json") for item in batches],
            "stats": {
                "batch_count": len(batches),
                "running_count": sum(item.job_status == "running" for item in batches),
                "review_count": sum(
                    item.stage in {"awaiting_review", "reviewing"} for item in batches
                ),
                "completed_count": sum(item.stage == "completed" for item in batches),
            },
        }

    def _source(self, source_id: str) -> SourceOption:
        item = next(
            (source for source in self.list_sources() if source.source_id == source_id),
            None,
        )
        if item is None:
            raise WorkbenchError("数据源不存在或不在受控 samples/data/inbox 目录中")
        return item

    def _profile(self, profile_id: str) -> YamlDatasetProfile:
        return ProfileCatalog.from_directory(self.profiles_directory).get(profile_id)

    def create_batch(self, *, name: str, source_id: str, profile_id: str) -> BatchRecord:
        name = name.strip()
        if not name:
            raise WorkbenchError("批次名称不能为空")
        source = self._source(source_id)
        profile = self._profile(profile_id)
        if profile.reader_id != source.reader_id:
            raise WorkbenchError(
                f"Profile {profile.profile_id} 需要 {profile.reader_id}，"
                f"但数据检测为 {source.reader_id}"
            )

        preview_manifest = IngestionService().ingest(
            Path(source.path), profile, checksums=False
        )
        batch_id = f"{_slug(name)}-{uuid.uuid4().hex[:8]}"
        batch_dir = self._batch_directory(batch_id)
        preview_path = IngestionService().write_manifest(
            preview_manifest, batch_dir / "00_preview"
        )
        preview = {
            "dataset_id": preview_manifest.dataset_id,
            "episode_count": preview_manifest.episode_count,
            "stream_count": sum(len(item.streams) for item in preview_manifest.episodes),
            "video_view_count": sum(
                stream.modality == Modality.RGB_VIDEO
                for item in preview_manifest.episodes
                for stream in item.streams
            ),
            "issues": sum(len(item.issues) for item in preview_manifest.episodes),
            "episodes": [
                {
                    "episode_id": item.episode_id,
                    "task": item.task.instruction,
                    "duration_seconds": item.duration_seconds,
                    "streams": [
                        {
                            "name": stream.name,
                            "role": stream.role,
                            "modality": stream.modality.value,
                        }
                        for stream in item.streams
                    ],
                }
                for item in preview_manifest.episodes[:20]
            ],
        }
        record = BatchRecord(
            batch_id=batch_id,
            name=name,
            source_id=source_id,
            source_uri=source.path,
            profile_id=profile.profile_id,
            profile_uri=str(profile.source_path),
            reader_id=source.reader_id,
            output_uri=str(batch_dir.resolve()),
            preview=preview,
            artifacts={"preview_manifest": str(preview_path.resolve())},
            events=[WorkbenchEvent(stage="draft", message="完成格式检测和字段映射预览")],
        )
        return self._save(record)

    # ------------------------------------------------------------------
    # Background operations
    # ------------------------------------------------------------------
    def _update(
        self,
        batch_id: str,
        *,
        event: WorkbenchEvent | None = None,
        **changes: Any,
    ) -> BatchRecord:
        with self._lock:
            record = self.get_batch(batch_id)
            for key, value in changes.items():
                setattr(record, key, value)
            if event is not None:
                record.events.append(event)
                record.events = record.events[-100:]
            return self._save(record)

    def _start(self, batch_id: str, operation: str, target: Callable[[], None]) -> BatchRecord:
        with self._lock:
            record = self.get_batch(batch_id)
            if record.job_status == "running":
                raise WorkbenchError("该批次已有任务正在运行")
            record.job_status = "running"
            record.active_operation = operation
            record.progress = 1
            record.error = None
            record.status_message = "任务已进入本机后台队列"
            record.events.append(
                WorkbenchEvent(stage=record.stage, message=f"开始任务：{operation}")
            )
            self._save(record)

        def guarded() -> None:
            try:
                target()
            except Exception as exc:  # keep browser job state actionable
                message = str(exc) or exc.__class__.__name__
                self._update(
                    batch_id,
                    stage="failed",
                    job_status="failed",
                    active_operation=None,
                    error=message,
                    status_message=message,
                    event=WorkbenchEvent(
                        level="error", stage=operation, message=f"任务失败：{message}"
                    ),
                )

        self._executor.submit(guarded)
        return self.get_batch(batch_id)

    def start_prepare(self, batch_id: str) -> BatchRecord:
        record = self.get_batch(batch_id)
        if record.stage != "draft":
            raise WorkbenchError("只有草稿批次可以执行导入与质检")
        return self._start(batch_id, "prepare", lambda: self._prepare(batch_id))

    def _prepare(self, batch_id: str) -> None:
        record = self._update(
            batch_id,
            stage="importing",
            progress=10,
            status_message="正在计算校验和并建立统一数据清单",
            event=WorkbenchEvent(stage="import", message="开始导入统一 Schema"),
        )
        batch_dir = Path(record.output_uri)
        manifest = IngestionService().ingest(
            Path(record.source_uri),
            YamlDatasetProfile.load(Path(record.profile_uri)),
            checksums=True,
        )
        manifest_path = IngestionService().write_manifest(manifest, batch_dir / "01_ingest")
        record.artifacts["dataset_manifest"] = str(manifest_path.resolve())
        self._save(record)
        self._update(
            batch_id,
            stage="quality_checking",
            progress=45,
            status_message="正在检测视频、时间轴和信号完整性",
            event=WorkbenchEvent(
                level="success",
                stage="import",
                message=f"已导入 {manifest.episode_count} 个 Episode",
            ),
        )
        _, summary = QualityService(QualityRuleSet.load(self.quality_rules)).run(
            manifest_path, batch_dir / "02_qc"
        )
        record = self.get_batch(batch_id)
        record.artifacts.update(
            {
                "curated_manifest": str((batch_dir / "02_qc" / "curated_manifest.json").resolve()),
                "quality_summary": str((batch_dir / "02_qc" / "quality_summary.json").resolve()),
            }
        )
        record.summaries["quality"] = summary.model_dump(mode="json")
        record.stage = "qc_blocked" if summary.blocked_count else "ready_for_agent"
        record.job_status = "succeeded"
        record.active_operation = None
        record.progress = 100
        record.status_message = (
            f"质检阻断 {summary.blocked_count} 个 Episode，请先处理数据问题"
            if summary.blocked_count
            else "导入与质检完成，可以运行 Agent 预标注"
        )
        record.events.append(
            WorkbenchEvent(
                level="warning" if summary.blocked_count else "success",
                stage="quality",
                message=(
                    f"质检完成：通过 {summary.passed_count}，警告 {summary.warning_count}，"
                    f"阻断 {summary.blocked_count}"
                ),
            )
        )
        self._save(record)

    def start_agent(self, batch_id: str, settings: ModelSettings) -> BatchRecord:
        record = self.get_batch(batch_id)
        if record.stage != "ready_for_agent":
            raise WorkbenchError("批次尚未通过导入与质检，不能运行 Agent")
        self._update(batch_id, model_settings=settings)
        return self._start(batch_id, "agent", lambda: self._run_agent(batch_id, settings))

    def _run_agent(self, batch_id: str, settings: ModelSettings) -> None:
        record = self._update(
            batch_id,
            stage="agent_running",
            progress=10,
            status_message=f"正在通过 {settings.provider}/{settings.model} 生成预标注",
            event=WorkbenchEvent(stage="agent", message="启动 LangGraph 语义预标注"),
        )
        model = build_vlm(
            provider=settings.provider,
            responses=self.replay_responses,
            model=settings.model,
            ollama_url=settings.ollama_url,
            model_base_url=settings.model_base_url,
            structured_output_method=settings.structured_output_method,
        )
        self._models[batch_id] = model
        _, summary, _ = AgentService(
            AgentConfig.load(self.agent_config), model, engine=settings.engine
        ).run(
            Path(record.artifacts["curated_manifest"]),
            Path(record.output_uri) / "03_agent",
        )
        record = self.get_batch(batch_id)
        agent_dir = Path(record.output_uri) / "03_agent"
        record.artifacts.update(
            {
                "agent_manifest": str((agent_dir / "agent_manifest.json").resolve()),
                "agent_summary": str((agent_dir / "agent_summary.json").resolve()),
                "agent_checkpoints": str((agent_dir / "agent_checkpoints.sqlite").resolve()),
            }
        )
        record.summaries["agent"] = summary.model_dump(mode="json")
        record.stage = "awaiting_review" if summary.review_count else "agent_complete"
        record.job_status = "succeeded" if not summary.failed_count else "failed"
        record.active_operation = None
        record.progress = 100
        record.error = (
            f"{summary.failed_count} 个 Episode 预标注失败" if summary.failed_count else None
        )
        record.status_message = (
            f"Agent 已生成 {summary.preannotated_count} 条提案，"
            f"{summary.review_count} 条等待人工复核"
        )
        record.events.append(
            WorkbenchEvent(
                level="warning" if summary.failed_count else "success",
                stage="agent",
                message=record.status_message,
            )
        )
        self._save(record)

    def wait_for_idle(self, batch_id: str, timeout_seconds: float = 30) -> BatchRecord:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            record = self.get_batch(batch_id)
            if record.job_status != "running":
                return record
            time.sleep(0.05)
        raise TimeoutError(f"batch {batch_id} did not become idle")

    # ------------------------------------------------------------------
    # Review workspace
    # ------------------------------------------------------------------
    def _manifest_path_for_review(self, record: BatchRecord) -> Path:
        path = Path(record.output_uri) / "04_review" / "reviewed_manifest.json"
        return path if path.is_file() else Path(record.artifacts["agent_manifest"])

    def _review_service(self, batch_id: str, *, require_model: bool = False) -> ReviewService:
        record = self.get_batch(batch_id)
        if "agent_manifest" not in record.artifacts:
            raise WorkbenchError("该批次还没有 Agent 结果")
        model = self._models.get(batch_id)
        if require_model and model is None:
            if record.model_settings is None:
                raise WorkbenchError("批次没有保存模型配置，无法定向重分析")
            settings = record.model_settings
            model = build_vlm(
                provider=settings.provider,
                responses=self.replay_responses,
                model=settings.model,
                ollama_url=settings.ollama_url,
                model_base_url=settings.model_base_url,
                structured_output_method=settings.structured_output_method,
            )
            self._models[batch_id] = model
        return ReviewService(
            Path(record.artifacts["agent_manifest"]),
            Path(record.output_uri) / "04_review",
            AgentConfig.load(self.agent_config),
            model=model,
        )

    def review_queue(self, batch_id: str) -> list[dict[str, Any]]:
        record = self.get_batch(batch_id)
        service = self._review_service(batch_id)
        manifest = DatasetManifest.model_validate_json(
            self._manifest_path_for_review(record).read_text(encoding="utf-8")
        )
        episodes = {item.episode_id: item for item in manifest.episodes}
        result: list[dict[str, Any]] = []
        for item in service.queue():
            episode = episodes[item.episode_id]
            videos = [
                {
                    "stream_name": stream.name,
                    "role": stream.role,
                    "duration_seconds": episode.duration_seconds,
                    "fps": stream.fps,
                    "url": (
                        f"/api/batches/{batch_id}/media/"
                        f"{item.episode_id}/{stream.name}"
                    ),
                }
                for stream in episode.streams
                if stream.modality == Modality.RGB_VIDEO and Path(stream.uri).is_file()
            ]
            contact_sheets = [
                {
                    "key": key,
                    "url": f"/api/batches/{batch_id}/evidence/{item.episode_id}/{key}",
                }
                for key in item.contact_sheets
            ]
            payload = item.model_dump(mode="json")
            if episode.semantic and episode.semantic.final_annotation_uri:
                try:
                    payload["proposal"] = SemanticAnnotation.model_validate_json(
                        Path(episode.semantic.final_annotation_uri).read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValueError):
                    pass
            payload["videos"] = videos
            payload["contact_sheets"] = contact_sheets
            payload["duration_seconds"] = episode.duration_seconds
            result.append(payload)
        return result

    def media_path(self, batch_id: str, episode_id: str, stream_name: str) -> Path:
        record = self.get_batch(batch_id)
        manifest = DatasetManifest.model_validate_json(
            self._manifest_path_for_review(record).read_text(encoding="utf-8")
        )
        episode = next((item for item in manifest.episodes if item.episode_id == episode_id), None)
        if episode is None:
            raise WorkbenchError("Episode 不存在")
        stream = next((item for item in episode.streams if item.name == stream_name), None)
        if stream is None or stream.modality != Modality.RGB_VIDEO:
            raise WorkbenchError("视频流不存在")
        path = Path(stream.uri).resolve()
        if not path.is_file():
            raise WorkbenchError("视频文件不存在")
        return self._browser_video(batch_id, episode_id, stream_name, path)

    def _browser_video(
        self,
        batch_id: str,
        episode_id: str,
        stream_name: str,
        source: Path,
    ) -> Path:
        """Return an H.264 fast-start preview without changing source media."""

        safe_stream = re.sub(r"[^a-zA-Z0-9_.-]+", "_", stream_name)
        preview = (
            self._batch_directory(batch_id)
            / "preview_media"
            / episode_id
            / f"{safe_stream}.mp4"
        )
        if preview.is_file() and preview.stat().st_size:
            return preview
        with self._preview_lock:
            if preview.is_file() and preview.stat().st_size:
                return preview
            preview.parent.mkdir(parents=True, exist_ok=True)
            temporary = preview.with_name(preview.stem + ".tmp.mp4")
            command = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary),
            ]
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                temporary.unlink(missing_ok=True)
                raise WorkbenchError(
                    f"无法生成浏览器预览视频：{completed.stderr.strip()}"
                )
            temporary.replace(preview)
        return preview

    def evidence_path(self, batch_id: str, episode_id: str, key: str) -> Path:
        item = next(
            (
                entry
                for entry in self._review_service(batch_id).queue()
                if entry.episode_id == episode_id
            ),
            None,
        )
        if item is None or key not in item.contact_sheets:
            raise WorkbenchError("证据图不存在")
        path = Path(item.contact_sheets[key]).resolve()
        if not path.is_file():
            raise WorkbenchError("证据图文件不存在")
        return path

    def submit_review(
        self,
        batch_id: str,
        episode_id: str,
        *,
        action: ReviewAction,
        reviewer: str,
        comment: str | None = None,
        annotation_payload: dict[str, Any] | None = None,
        error_types: list[str] | None = None,
        target_views: list[str] | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> dict[str, Any]:
        interval = None
        if start_seconds is not None or end_seconds is not None:
            if start_seconds is None or end_seconds is None:
                raise WorkbenchError("可疑区间必须同时填写开始和结束时间")
            interval = TimeInterval(start_seconds=start_seconds, end_seconds=end_seconds)
        feedback = (
            ReanalysisFeedback(
                error_types=[ReanalysisErrorType(item) for item in (error_types or [])],
                target_views=target_views or [],
                interval=interval,
                comment=comment,
            )
            if action == ReviewAction.REANALYZE
            else None
        )
        annotation = (
            SemanticAnnotation.model_validate(annotation_payload)
            if annotation_payload is not None
            else None
        )
        manifest, review_record = self._review_service(
            batch_id, require_model=action == ReviewAction.REANALYZE
        ).submit(
            episode_id,
            action=action,
            reviewer=reviewer,
            annotation=annotation,
            comment=comment,
            reanalysis_feedback=feedback,
        )
        summary_path = (
            Path(self.get_batch(batch_id).output_uri)
            / "04_review"
            / "review_summary.json"
        )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        record = self.get_batch(batch_id)
        record.artifacts.update(
            {
                "reviewed_manifest": str(
                    (Path(record.output_uri) / "04_review" / "reviewed_manifest.json").resolve()
                ),
                "review_summary": str(summary_path.resolve()),
            }
        )
        record.summaries["review"] = summary
        record.stage = "review_complete" if summary["pending_count"] == 0 else "reviewing"
        record.status_message = (
            f"复核进度：已批准 {summary['approved_count']}，"
            f"已拒绝 {summary['rejected_count']}，待处理 {summary['pending_count']}"
        )
        record.events.append(
            WorkbenchEvent(
                level="success" if action == ReviewAction.APPROVE else "info",
                stage="review",
                message=f"{reviewer} 对 {episode_id} 执行 {action.value}",
            )
        )
        self._save(record)
        episode = next(item for item in manifest.episodes if item.episode_id == episode_id)
        return {
            "record": review_record.model_dump(mode="json"),
            "episode_status": episode.semantic.status if episode.semantic else None,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def start_export(self, batch_id: str, export_type: str) -> BatchRecord:
        if export_type not in {"edca_bundle", "lerobot_v3"}:
            raise WorkbenchError("不支持的导出格式")
        record = self.get_batch(batch_id)
        if "reviewed_manifest" not in record.artifacts:
            raise WorkbenchError("尚未产生人工复核结果")
        return self._start(
            batch_id,
            f"export:{export_type}",
            lambda: self._export(batch_id, export_type),
        )

    def _export(self, batch_id: str, export_type: str) -> None:
        record = self._update(
            batch_id,
            stage="exporting",
            progress=20,
            status_message="正在整理已批准 Episode 和审计文件",
            event=WorkbenchEvent(stage="export", message=f"开始导出 {export_type}"),
        )
        reviewed_path = Path(record.artifacts["reviewed_manifest"])
        manifest = DatasetManifest.model_validate_json(reviewed_path.read_text(encoding="utf-8"))
        approved_ids = {
            episode.episode_id
            for episode in manifest.episodes
            if episode.semantic is not None and episode.semantic.status == "approved"
        }
        if not approved_ids:
            raise WorkbenchError("没有已批准的 Episode 可以导出")
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        export_id = f"{export_type}-{timestamp}-{uuid.uuid4().hex[:6]}"
        output = Path(record.output_uri) / "05_exports" / export_id
        if export_type == "edca_bundle":
            report, _ = EdcaBundleExporter().export(
                reviewed_path, output, episode_ids=approved_ids
            )
        else:
            report, _ = LeRobotV3Exporter().export(
                reviewed_path, output, episode_ids=approved_ids
            )
        archive_uri = None
        if report.eligible:
            archive_base = output.parent / export_id
            archive_uri = shutil.make_archive(str(archive_base), "zip", root_dir=output)
        export_record = ExportRecord(
            export_id=export_id,
            export_type=export_type,
            eligible=report.eligible,
            episode_count=len(approved_ids),
            output_uri=str(output.resolve()),
            archive_uri=str(Path(archive_uri).resolve()) if archive_uri else None,
            checks=[item.model_dump(mode="json") for item in report.checks],
        )
        record = self.get_batch(batch_id)
        record.exports.append(export_record)
        record.stage = "completed" if report.eligible else "review_complete"
        record.job_status = "succeeded"
        record.active_operation = None
        record.progress = 100
        record.error = None
        record.status_message = (
            f"导出完成：{export_id}" if report.eligible else "导出资格检查未通过，请查看原因"
        )
        record.events.append(
            WorkbenchEvent(
                level="success" if report.eligible else "warning",
                stage="export",
                message=record.status_message,
            )
        )
        self._save(record)

    def download_path(self, batch_id: str, export_id: str) -> Path:
        record = self.get_batch(batch_id)
        export = next((item for item in record.exports if item.export_id == export_id), None)
        if export is None or not export.archive_uri:
            raise WorkbenchError("导出压缩包不存在")
        path = Path(export.archive_uri).resolve()
        if not path.is_file():
            raise WorkbenchError("导出压缩包已被移动或删除")
        return path
