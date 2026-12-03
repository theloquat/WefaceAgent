"""Metadata-first LeRobot v3 reader.

The reader does not decode every frame. It reconstructs episode boundaries,
video shard locations and Parquet signal columns so later stages can process
only the required evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from edca.errors import ReaderError
from edca.ingest.contracts import RawEpisode, RawEpisodeRef, RawStream

STANDARD_COLUMNS = {
    "episode_index",
    "frame_index",
    "index",
    "task_index",
}


class LeRobotV3Reader:
    reader_id = "lerobot_v3"
    version = "0.1.0"

    def can_read(self, source: Path) -> bool:
        info_path = source / "meta" / "info.json"
        if not info_path.is_file():
            return False
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        version = str(info.get("codebase_version", "")).lower().lstrip("v")
        return version.startswith("3")

    def scan(self, source: Path) -> list[RawEpisodeRef]:
        source = source.expanduser().resolve()
        if not self.can_read(source):
            raise ReaderError(f"'{source}' is not a recognized LeRobot v3 dataset")

        rows = self._episode_rows(source)
        if not rows:
            raise ReaderError(
                "LeRobot v3 metadata contains no episodes; expected "
                "meta/episodes/**/*.parquet or meta/episodes.jsonl"
            )

        refs: list[RawEpisodeRef] = []
        for ordinal, row in enumerate(rows):
            episode_index = int(row.get("episode_index", ordinal))
            refs.append(
                RawEpisodeRef(
                    external_id=f"episode_{episode_index:06d}",
                    source_root=source,
                    locator=source,
                    metadata=row,
                )
            )
        return refs

    def read(self, ref: RawEpisodeRef) -> RawEpisode:
        root = ref.source_root
        info = self._load_json(root / "meta" / "info.json")
        row = ref.metadata
        features: dict[str, dict[str, Any]] = info.get("features", {})
        fps = self._as_float(info.get("fps"))
        frame_count = self._frame_count(row)
        streams: list[RawStream] = []

        data_chunk = int(row.get("data/chunk_index", row.get("chunk_index", 0)))
        data_file = int(row.get("data/file_index", row.get("file_index", 0)))
        data_path = self._format_path(
            root,
            str(
                info.get(
                    "data_path",
                    "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                )
            ),
            chunk_index=data_chunk,
            file_index=data_file,
        )

        for key, feature in features.items():
            dtype = str(feature.get("dtype", "unknown"))
            shape = self._shape(feature.get("shape"))
            feature_fps = self._as_float(feature.get("fps")) or fps
            if dtype == "video":
                video_chunk = int(row.get(f"videos/{key}/chunk_index", data_chunk))
                video_file = int(row.get(f"videos/{key}/file_index", data_file))
                video_path = self._format_path(
                    root,
                    str(
                        info.get(
                            "video_path",
                            "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                        )
                    ),
                    video_key=key,
                    chunk_index=video_chunk,
                    file_index=video_file,
                )
                streams.append(
                    RawStream(
                        key=key,
                        uri=str(video_path),
                        storage="mp4",
                        dtype=dtype,
                        shape=shape,
                        fps=feature_fps,
                        metadata={
                            "exists": video_path.exists(),
                            "from_timestamp": row.get(f"videos/{key}/from_timestamp"),
                            "to_timestamp": row.get(f"videos/{key}/to_timestamp"),
                        },
                    )
                )
            elif key not in STANDARD_COLUMNS:
                streams.append(
                    RawStream(
                        key=key,
                        uri=str(data_path),
                        storage="parquet_column",
                        dtype=dtype,
                        shape=shape,
                        fps=feature_fps,
                        metadata={
                            "source_column": key,
                            "dataset_from_index": row.get("dataset_from_index"),
                            "dataset_to_index": row.get("dataset_to_index"),
                            "exists": data_path.exists(),
                        },
                    )
                )

        task_instruction = self._task_instruction(root, row)
        metadata = {
            "task": {"instruction": task_instruction},
            "lerobot": {
                "tasks": row.get("tasks", []),
                "task_index": row.get("task_index"),
                "episode": row,
                "info": info,
            },
        }
        return RawEpisode(
            external_id=ref.external_id,
            dataset_id=str(info.get("repo_id") or root.name),
            source_root=root,
            raw_format="lerobot_v3",
            streams=streams,
            metadata=metadata,
            frame_count=frame_count,
            duration_seconds=(frame_count / fps) if frame_count is not None and fps else None,
        )

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReaderError(f"cannot read JSON metadata '{path}': {exc}") from exc

    def _episode_rows(self, root: Path) -> list[dict[str, Any]]:
        parquet_paths = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
        if parquet_paths:
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ReaderError(
                    "PyArrow is required to read LeRobot v3 episode metadata"
                ) from exc
            rows: list[dict[str, Any]] = []
            for path in parquet_paths:
                rows.extend(pq.read_table(path).to_pylist())
            return rows

        jsonl_path = root / "meta" / "episodes.jsonl"
        if jsonl_path.is_file():
            return self._read_jsonl(jsonl_path)
        return []

    def _task_instruction(self, root: Path, row: dict[str, Any]) -> str | None:
        tasks = row.get("tasks")
        if isinstance(tasks, list) and tasks:
            return str(tasks[0])
        if isinstance(tasks, str) and tasks:
            return tasks

        task_index = row.get("task_index")
        if task_index is None:
            return None
        task_map = self._task_map(root)
        return task_map.get(int(task_index))

    def _task_map(self, root: Path) -> dict[int, str]:
        jsonl_path = root / "meta" / "tasks.jsonl"
        if jsonl_path.is_file():
            result: dict[int, str] = {}
            for ordinal, row in enumerate(self._read_jsonl(jsonl_path)):
                index = int(row.get("task_index", ordinal))
                value = row.get("task") or row.get("instruction")
                if value is not None:
                    result[index] = str(value)
            return result

        parquet_path = root / "meta" / "tasks.parquet"
        if parquet_path.is_file():
            try:
                import pyarrow.parquet as pq
            except ImportError:
                return {}
            result = {}
            for ordinal, row in enumerate(pq.read_table(parquet_path).to_pylist()):
                index = int(row.get("task_index", ordinal))
                value = row.get("task") or row.get("instruction")
                if value is not None:
                    result[index] = str(value)
            return result
        return {}

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReaderError(f"cannot read JSONL metadata '{path}': {exc}") from exc
        return rows

    @staticmethod
    def _format_path(root: Path, template: str, **values: Any) -> Path:
        try:
            relative = template.format(**values)
        except (KeyError, ValueError) as exc:
            raise ReaderError(f"unsupported LeRobot path template '{template}': {exc}") from exc
        root = root.resolve()
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ReaderError(
                f"LeRobot path template escapes the dataset root: '{template}'"
            ) from exc
        return candidate

    @staticmethod
    def _frame_count(row: dict[str, Any]) -> int | None:
        if row.get("length") is not None:
            return int(row["length"])
        start = row.get("dataset_from_index")
        end = row.get("dataset_to_index")
        if start is not None and end is not None:
            return int(end) - int(start)
        return None

    @staticmethod
    def _shape(value: Any) -> tuple[int, ...] | None:
        if isinstance(value, (list, tuple)):
            return tuple(int(item) for item in value)
        return None

    @staticmethod
    def _as_float(value: Any) -> float | None:
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None
