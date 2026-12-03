"""Small explicit registry; detection order is deterministic and testable."""

from __future__ import annotations

from pathlib import Path

from edca.errors import ReaderDetectionError
from edca.ingest.contracts import FormatReader


class ReaderRegistry:
    def __init__(self) -> None:
        self._readers: dict[str, FormatReader] = {}

    def register(self, reader: FormatReader) -> None:
        if reader.reader_id in self._readers:
            raise ValueError(f"reader already registered: {reader.reader_id}")
        self._readers[reader.reader_id] = reader

    def get(self, reader_id: str) -> FormatReader:
        try:
            return self._readers[reader_id]
        except KeyError as exc:
            available = ", ".join(self.list_ids()) or "<none>"
            raise ReaderDetectionError(
                f"unknown reader '{reader_id}'; available readers: {available}"
            ) from exc

    def detect(self, source: Path) -> FormatReader:
        matches = [reader for reader in self._readers.values() if reader.can_read(source)]
        if not matches:
            raise ReaderDetectionError(
                f"no reader recognized '{source}'. "
                "The source may need a new FormatReader or a legal vendor export."
            )
        if len(matches) > 1:
            ids = ", ".join(reader.reader_id for reader in matches)
            raise ReaderDetectionError(
                f"ambiguous source '{source}'; matching readers: {ids}. Select one explicitly."
            )
        return matches[0]

    def list_ids(self) -> list[str]:
        return sorted(self._readers)


def builtin_registry() -> ReaderRegistry:
    from edca.ingest.readers.generic_media import GenericMediaReader
    from edca.ingest.readers.lerobot_v3 import LeRobotV3Reader

    registry = ReaderRegistry()
    registry.register(LeRobotV3Reader())
    registry.register(GenericMediaReader())
    return registry
