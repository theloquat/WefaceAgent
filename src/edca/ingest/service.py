"""Reader/Profile composition and manifest persistence."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from edca.domain import (
    CanonicalEpisode,
    CapabilityAssessment,
    DatasetManifest,
    Provenance,
    SourceDescriptor,
    ToolVersion,
)
from edca.errors import IngestionError, ProfileError
from edca.ingest.profiles import YamlDatasetProfile
from edca.ingest.registry import ReaderRegistry, builtin_registry


class IngestionService:
    def __init__(self, registry: ReaderRegistry | None = None) -> None:
        self.registry = registry or builtin_registry()
        self._checksum_cache: dict[str, str] = {}

    def detect(self, source: Path) -> str:
        return self.registry.detect(source.expanduser().resolve()).reader_id

    def ingest(
        self,
        source: Path,
        profile: YamlDatasetProfile,
        *,
        reader_id: str | None = None,
        checksums: bool = True,
    ) -> DatasetManifest:
        source = source.expanduser().resolve()
        reader = self.registry.get(reader_id) if reader_id else self.registry.detect(source)
        if profile.reader_id != reader.reader_id:
            raise ProfileError(
                f"profile '{profile.profile_id}' expects reader "
                f"'{profile.reader_id}', got '{reader.reader_id}'"
            )

        refs = reader.scan(source)
        episodes: list[CanonicalEpisode] = []
        for ref in refs:
            raw = reader.read(ref)
            streams, issues = profile.map_streams(raw)
            task = profile.map_task(raw)
            embodiment = profile.map_embodiment(raw)
            checksum_map = self._checksums(stream.uri for stream in streams) if checksums else {}
            observed = sorted({stream.modality for stream in streams}, key=str)
            capability = CapabilityAssessment(observed_modalities=observed)
            episode_id = self._episode_id(raw.dataset_id, raw.external_id)
            episodes.append(
                CanonicalEpisode(
                    episode_id=episode_id,
                    source=SourceDescriptor(
                        dataset_id=raw.dataset_id,
                        root_uri=str(raw.source_root),
                        source_format=raw.raw_format,
                        reader=ToolVersion(tool_id=reader.reader_id, version=reader.version),
                        profile=ToolVersion(tool_id=profile.profile_id, version=profile.version),
                    ),
                    task=task,
                    embodiment=embodiment,
                    streams=streams,
                    frame_count=raw.frame_count,
                    duration_seconds=raw.duration_seconds,
                    capability=capability,
                    provenance=Provenance(
                        checksums_sha256=checksum_map,
                        source_metadata=raw.metadata,
                    ),
                    issues=issues,
                )
            )

        dataset_id = episodes[0].source.dataset_id if episodes else source.name
        return DatasetManifest(
            dataset_id=dataset_id,
            source_uri=str(source),
            episode_count=len(episodes),
            reader=ToolVersion(tool_id=reader.reader_id, version=reader.version),
            profile=ToolVersion(tool_id=profile.profile_id, version=profile.version),
            episodes=episodes,
        )

    def write_manifest(self, manifest: DatasetManifest, output: Path) -> Path:
        output = output.expanduser().resolve()
        episodes_dir = output / "episodes"
        try:
            episodes_dir.mkdir(parents=True, exist_ok=True)
            for episode in manifest.episodes:
                self._write_json(
                    episodes_dir / f"{episode.episode_id}.json",
                    episode.model_dump(mode="json"),
                )
            manifest_path = output / "dataset_manifest.json"
            self._write_json(manifest_path, manifest.model_dump(mode="json"))
            return manifest_path
        except OSError as exc:
            raise IngestionError(f"cannot write manifest to '{output}': {exc}") from exc

    def _checksums(self, uris: object) -> dict[str, str]:
        checksums: dict[str, str] = {}
        for uri in uris:
            path = Path(str(uri))
            if not path.is_file():
                continue
            key = str(path)
            if key not in self._checksum_cache:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                self._checksum_cache[key] = digest.hexdigest()
            checksums[key] = self._checksum_cache[key]
        return checksums

    @staticmethod
    def _episode_id(dataset_id: str, external_id: str) -> str:
        def slug(value: str) -> str:
            result = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
            return result or "unknown"

        return f"{slug(dataset_id)}__{slug(external_id)}"

    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
