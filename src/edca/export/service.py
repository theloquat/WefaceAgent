"""Self-contained EDCA Bundle and guarded LeRobot v3 preservation export."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from edca.agent import SemanticAnnotation
from edca.agent.tools import write_json
from edca.domain import CanonicalEpisode, CapabilityLevel, DatasetManifest, Modality
from edca.errors import ExportError
from edca.export.models import (
    BundleEpisode,
    EdcaBundleManifest,
    EligibilityCheck,
    ExportEligibilityReport,
    LeRobotExportSummary,
)
from edca.ingest.readers import LeRobotV3Reader


def _load_manifest(path: Path) -> DatasetManifest:
    try:
        return DatasetManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExportError(f"cannot load reviewed manifest '{path}': {exc}") from exc


def _selected(
    manifest: DatasetManifest,
    episode_ids: set[str] | None,
) -> list[CanonicalEpisode]:
    episodes = [
        episode
        for episode in manifest.episodes
        if episode_ids is None or episode.episode_id in episode_ids
    ]
    if episode_ids is not None:
        missing = episode_ids - {episode.episode_id for episode in episodes}
        if missing:
            raise ExportError(f"Episode IDs not found: {sorted(missing)}")
    if not episodes:
        raise ExportError("no Episodes selected for export")
    return episodes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "stream"


def _approved_check(episode: CanonicalEpisode) -> EligibilityCheck:
    passed = (
        episode.capability.level == CapabilityLevel.C2_SEMANTIC_READY
        and episode.semantic is not None
        and episode.semantic.status == "approved"
        and bool(episode.semantic.final_annotation_uri)
    )
    return EligibilityCheck(
        check_id=f"{episode.episode_id}.semantic_approved",
        passed=passed,
        message=(
            "human-approved C2 annotation is available"
            if passed
            else "human-approved C2 annotation is required"
        ),
    )


def _ensure_target(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ExportError(f"export target '{output}' is not empty")
    output.mkdir(parents=True, exist_ok=True)


class EdcaBundleExporter:
    def export(
        self,
        reviewed_manifest_path: Path,
        output: Path,
        *,
        episode_ids: set[str] | None = None,
    ) -> tuple[ExportEligibilityReport, EdcaBundleManifest | None]:
        reviewed_manifest_path = reviewed_manifest_path.expanduser().resolve()
        output = output.expanduser().resolve()
        manifest = _load_manifest(reviewed_manifest_path)
        episodes = _selected(manifest, episode_ids)
        checks = [_approved_check(episode) for episode in episodes]
        report = ExportEligibilityReport(
            export_type="edca_bundle",
            dataset_id=manifest.dataset_id,
            eligible=all(check.passed for check in checks),
            checks=checks,
            episode_ids=[episode.episode_id for episode in episodes],
            output_uri=str(output),
            disclaimer=(
                "EDCA Bundle preserves approved semantics and source streams; "
                "it does not certify policy-training readiness."
            ),
        )
        if not report.eligible:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "export_eligibility.json", report.model_dump(mode="json"))
            return report, None

        _ensure_target(output)
        bundle_episodes: list[BundleEpisode] = []
        for episode in episodes:
            directory = output / "episodes" / episode.episode_id
            directory.mkdir(parents=True)
            bundled_episode = episode.model_copy(deep=True)
            copied: dict[str, str] = {}
            for index, stream in enumerate(bundled_episode.streams):
                source = Path(stream.uri)
                if not source.is_file():
                    raise ExportError(f"source stream does not exist: '{source}'")
                source_key = str(source.resolve())
                if source_key not in copied:
                    target = (
                        directory / "streams" / f"{index:02d}_{_slug(stream.name)}{source.suffix}"
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    copied[source_key] = str(target.relative_to(directory))
                stream.uri = copied[source_key]

            semantic = episode.semantic
            if semantic is None or not semantic.final_annotation_uri:
                raise ExportError("approved annotation reference disappeared during export")
            annotation_target = directory / "annotation.json"
            quality_target = directory / "quality_report.json"
            review_target = directory / "review_record.json"
            shutil.copy2(semantic.final_annotation_uri, annotation_target)
            if episode.quality is None:
                raise ExportError("C2 Episode has no quality report reference")
            shutil.copy2(episode.quality.report_uri, quality_target)
            if not semantic.review_record_uri:
                raise ExportError("approved Episode has no review record reference")
            shutil.copy2(semantic.review_record_uri, review_target)
            write_json(directory / "manifest.json", bundled_episode.model_dump(mode="json"))
            write_json(
                directory / "provenance.json",
                episode.provenance.model_dump(mode="json"),
            )
            bundle_episodes.append(
                BundleEpisode(
                    episode_id=episode.episode_id,
                    directory=str(directory.relative_to(output)),
                    annotation_uri=str(annotation_target.relative_to(output)),
                    quality_report_uri=str(quality_target.relative_to(output)),
                    review_record_uri=str(review_target.relative_to(output)),
                    stream_count=len(episode.streams),
                )
            )

        write_json(output / "export_eligibility.json", report.model_dump(mode="json"))
        checksums = {
            str(path.relative_to(output)): _sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        }
        bundle = EdcaBundleManifest(
            dataset_id=manifest.dataset_id,
            episodes=bundle_episodes,
            checksums_sha256=checksums,
        )
        write_json(output / "bundle_manifest.json", bundle.model_dump(mode="json"))
        return report, bundle


class LeRobotV3Exporter:
    REQUIRED_MODALITIES = {
        Modality.RGB_VIDEO,
        Modality.STATE,
        Modality.ACTION,
        Modality.TIMESTAMP,
    }

    def eligibility(
        self,
        manifest: DatasetManifest,
        episodes: list[CanonicalEpisode],
        output: Path,
    ) -> ExportEligibilityReport:
        checks: list[EligibilityCheck] = []
        for episode in episodes:
            checks.append(_approved_check(episode))
            modalities = {stream.modality for stream in episode.streams}
            missing = sorted(item.value for item in self.REQUIRED_MODALITIES - modalities)
            checks.append(
                EligibilityCheck(
                    check_id=f"{episode.episode_id}.required_modalities",
                    passed=not missing,
                    message=(
                        "rgb_video/state/action/timestamp are present"
                        if not missing
                        else f"missing modalities: {missing}"
                    ),
                )
            )
            source_ok = episode.source.source_format == "lerobot_v3"
            checks.append(
                EligibilityCheck(
                    check_id=f"{episode.episode_id}.source_semantics",
                    passed=source_ok,
                    message=(
                        "source already uses LeRobot v3 control semantics"
                        if source_ok
                        else (
                            "PoC refuses to invent LeRobot control semantics for a "
                            f"'{episode.source.source_format}' source"
                        )
                    ),
                )
            )
            robot_ok = bool(episode.embodiment.robot_type)
            checks.append(
                EligibilityCheck(
                    check_id=f"{episode.episode_id}.robot_type",
                    passed=robot_ok,
                    message=(
                        f"robot_type={episode.embodiment.robot_type}"
                        if robot_ok
                        else "robot_type metadata is required"
                    ),
                )
            )
        return ExportEligibilityReport(
            export_type="lerobot_v3_preservation",
            dataset_id=manifest.dataset_id,
            eligible=all(check.passed for check in checks if check.required),
            checks=checks,
            episode_ids=[episode.episode_id for episode in episodes],
            output_uri=str(output),
            disclaimer=(
                "This export preserves existing source state/action signals and adds an "
                "EDCA semantic sidecar. It does not infer controls or certify cross-robot "
                "compatibility, calibration, units or sensor alignment."
            ),
        )

    def export(
        self,
        reviewed_manifest_path: Path,
        output: Path,
        *,
        episode_ids: set[str] | None = None,
    ) -> tuple[ExportEligibilityReport, LeRobotExportSummary | None]:
        reviewed_manifest_path = reviewed_manifest_path.expanduser().resolve()
        output = output.expanduser().resolve()
        manifest = _load_manifest(reviewed_manifest_path)
        episodes = _selected(manifest, episode_ids)
        report = self.eligibility(manifest, episodes, output)
        if not report.eligible:
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / "export_eligibility.json", report.model_dump(mode="json"))
            return report, None

        _ensure_target(output)
        first_info = episodes[0].provenance.source_metadata["lerobot"]["info"]
        info = dict(first_info)
        features = dict(info.get("features", {}))
        tasks: list[str] = []
        episode_rows: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        global_index = 0

        for episode_index, episode in enumerate(episodes):
            semantic = episode.semantic
            if semantic is None or not semantic.final_annotation_uri:
                raise ExportError("approved annotation reference disappeared")
            annotation = SemanticAnnotation.model_validate_json(
                Path(semantic.final_annotation_uri).read_text(encoding="utf-8")
            )
            if annotation.task_description not in tasks:
                tasks.append(annotation.task_description)
            task_index = tasks.index(annotation.task_description)
            signal_streams = [
                stream for stream in episode.streams if stream.storage == "parquet_column"
            ]
            source_data = Path(signal_streams[0].uri)
            table = pq.read_table(source_data)
            start = int(signal_streams[0].metadata.get("dataset_from_index") or 0)
            end_value = signal_streams[0].metadata.get("dataset_to_index")
            length = episode.frame_count or (
                int(end_value) - start if end_value is not None else len(table)
            )
            if start < 0 or start + length > len(table):
                start = 0
                length = min(length, len(table))
            table = table.slice(start, length)
            table = self._replace_column(table, "episode_index", [episode_index] * length)
            table = self._replace_column(table, "frame_index", list(range(length)))
            table = self._replace_column(
                table,
                "index",
                list(range(global_index, global_index + length)),
            )
            table = self._replace_column(table, "task_index", [task_index] * length)
            data_path = output / "data" / "chunk-000" / f"file-{episode_index:03d}.parquet"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, data_path)

            row: dict[str, Any] = {
                "episode_index": episode_index,
                "length": length,
                "tasks": [annotation.task_description],
                "data/chunk_index": 0,
                "data/file_index": episode_index,
                "dataset_from_index": global_index,
                "dataset_to_index": global_index + length,
            }
            for stream in (item for item in episode.streams if item.modality == Modality.RGB_VIDEO):
                target = (
                    output
                    / "videos"
                    / stream.source_key
                    / "chunk-000"
                    / f"file-{episode_index:03d}.mp4"
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                from_time = float(stream.metadata.get("from_timestamp") or 0)
                to_value = stream.metadata.get("to_timestamp")
                to_time = (
                    float(to_value)
                    if to_value is not None
                    else from_time + (episode.duration_seconds or length / (stream.fps or 1))
                )
                self._trim_video(Path(stream.uri), target, from_time, to_time)
                prefix = f"videos/{stream.source_key}"
                row[f"{prefix}/chunk_index"] = 0
                row[f"{prefix}/file_index"] = episode_index
                row[f"{prefix}/from_timestamp"] = 0.0
                row[f"{prefix}/to_timestamp"] = max(to_time - from_time, 0)

            episode_rows.append(row)
            annotations.append(
                {
                    "episode_index": episode_index,
                    "episode_id": episode.episode_id,
                    "annotation": annotation.model_dump(mode="json"),
                    "review_record_uri": semantic.review_record_uri,
                }
            )
            global_index += length

        info.update(
            {
                "codebase_version": "v3.0",
                "repo_id": f"edca/{_slug(manifest.dataset_id)}",
                "total_episodes": len(episodes),
                "total_frames": global_index,
                "total_tasks": len(tasks),
                "data_path": ("data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"),
                "video_path": (
                    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                ),
                "features": features,
            }
        )
        write_json(output / "meta" / "info.json", info)
        tasks_path = output / "meta" / "tasks.jsonl"
        tasks_path.parent.mkdir(parents=True, exist_ok=True)
        tasks_path.write_text(
            "".join(
                json.dumps({"task_index": index, "task": task}, ensure_ascii=False) + "\n"
                for index, task in enumerate(tasks)
            ),
            encoding="utf-8",
        )
        episodes_path = output / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        episodes_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(episode_rows), episodes_path)
        annotation_path = output / "meta" / "edca_annotations.jsonl"
        annotation_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in annotations),
            encoding="utf-8",
        )
        reader = LeRobotV3Reader()
        roundtrip_valid = reader.can_read(output) and len(reader.scan(output)) == len(episodes)
        summary = LeRobotExportSummary(
            dataset_id=manifest.dataset_id,
            episode_count=len(episodes),
            frame_count=global_index,
            task_count=len(tasks),
            roundtrip_valid=roundtrip_valid,
            annotation_sidecar_uri=str(annotation_path.resolve()),
            capability_statement=report.disclaimer,
        )
        write_json(output / "export_summary.json", summary.model_dump(mode="json"))
        write_json(output / "export_eligibility.json", report.model_dump(mode="json"))
        return report, summary

    @staticmethod
    def _replace_column(table: pa.Table, name: str, values: list[int]) -> pa.Table:
        array = pa.array(values)
        if name in table.column_names:
            return table.set_column(table.column_names.index(name), name, array)
        return table.append_column(name, array)

    @staticmethod
    def _trim_video(source: Path, target: Path, start: float, end: float) -> None:
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start:.6f}",
            "-to",
            f"{end:.6f}",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "3",
            str(target),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise ExportError(f"cannot export video '{source}': {completed.stderr.strip()}")
