"""Reader for a legal, local bundle of episode directories and media files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from edca.errors import ReaderError
from edca.ingest.contracts import RawEpisode, RawEpisodeRef, RawStream

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


class GenericMediaReader:
    reader_id = "generic_media"
    version = "0.1.0"

    def can_read(self, source: Path) -> bool:
        if not source.is_dir():
            return False
        if self._video_files(source):
            return True
        return any(child.is_dir() and self._video_files(child) for child in source.iterdir())

    def scan(self, source: Path) -> list[RawEpisodeRef]:
        source = source.expanduser().resolve()
        if not self.can_read(source):
            raise ReaderError(f"'{source}' does not contain a supported local media bundle")

        episode_dirs = (
            [source]
            if self._video_files(source)
            else sorted(
                child for child in source.iterdir() if child.is_dir() and self._video_files(child)
            )
        )
        return [
            RawEpisodeRef(
                external_id=episode_dir.name,
                source_root=source,
                locator=episode_dir,
            )
            for episode_dir in episode_dirs
        ]

    def read(self, ref: RawEpisodeRef) -> RawEpisode:
        episode_dir = ref.locator
        videos = self._video_files(episode_dir)
        if not videos:
            raise ReaderError(f"episode '{episode_dir}' contains no supported video files")

        metadata: dict[str, Any] = {}
        task_path = episode_dir / "task.json"
        if task_path.exists():
            try:
                metadata["task"] = json.loads(task_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ReaderError(f"invalid task metadata: {task_path}: {exc}") from exc

        streams = [
            RawStream(
                key=video.name,
                uri=str(video),
                storage=video.suffix.lstrip(".").lower(),
                metadata={"size_bytes": video.stat().st_size},
            )
            for video in videos
        ]
        return RawEpisode(
            external_id=ref.external_id,
            dataset_id=ref.source_root.name,
            source_root=ref.source_root,
            raw_format="generic_media",
            streams=streams,
            metadata=metadata,
        )

    @staticmethod
    def _video_files(directory: Path) -> list[Path]:
        try:
            return sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
            )
        except OSError:
            return []
