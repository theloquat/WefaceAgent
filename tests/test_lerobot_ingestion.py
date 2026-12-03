from __future__ import annotations

from pathlib import Path

import pytest

from edca.domain import Modality
from edca.errors import ReaderError
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.ingest.readers import LeRobotV3Reader
from tests.helpers import lerobot_fixture

PROFILE = Path("configs/profiles/lerobot_standard_v3.yaml")


def test_lerobot_reader_recovers_episode_and_streams(tmp_path: Path) -> None:
    source = lerobot_fixture(tmp_path)
    reader = LeRobotV3Reader()
    assert reader.can_read(source)
    refs = reader.scan(source)
    assert len(refs) == 1
    raw = reader.read(refs[0])
    assert raw.external_id == "episode_000000"
    assert raw.frame_count == 10
    assert raw.duration_seconds == 1.0
    assert raw.metadata["task"]["instruction"] == "move the cup"
    assert {stream.key for stream in raw.streams} == {
        "observation.images.head",
        "observation.state",
        "action",
        "timestamp",
    }


def test_lerobot_ingestion_uses_same_canonical_contract(tmp_path: Path) -> None:
    source = lerobot_fixture(tmp_path)
    manifest = IngestionService().ingest(source, YamlDatasetProfile.load(PROFILE))
    episode = manifest.episodes[0]
    assert episode.source.source_format == "lerobot_v3"
    assert episode.embodiment.robot_type == "test_arm"
    assert episode.frame_count == 10
    assert episode.task.instruction == "move the cup"
    by_name = {stream.name: stream for stream in episode.streams}
    assert by_name["observation.images.head"].role == "head"
    assert by_name["robot.state"].modality == Modality.STATE
    assert by_name["robot.action"].modality == Modality.ACTION
    assert by_name["time.timestamp"].modality == Modality.TIMESTAMP
    assert len(episode.provenance.checksums_sha256) == 2


def test_non_v3_dataset_is_not_claimed(tmp_path: Path) -> None:
    source = lerobot_fixture(tmp_path)
    info = source / "meta" / "info.json"
    info.write_text(info.read_text().replace("v3.0", "v2.1"))
    assert not LeRobotV3Reader().can_read(source)


def test_lerobot_path_template_cannot_escape_dataset_root(tmp_path: Path) -> None:
    source = lerobot_fixture(tmp_path)
    info_path = source / "meta" / "info.json"
    payload = info_path.read_text(encoding="utf-8").replace(
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "../outside.parquet",
    )
    info_path.write_text(payload, encoding="utf-8")
    reader = LeRobotV3Reader()
    with pytest.raises(ReaderError, match="escapes the dataset root"):
        reader.read(reader.scan(source)[0])
