from __future__ import annotations

from pathlib import Path

from edca.domain import CapabilityLevel, Modality
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.ingest.readers import GenericMediaReader
from tests.helpers import generic_fixture

PROFILE = Path("configs/profiles/generic_multiview.yaml")


def test_generic_reader_scans_episode_directories(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path)
    reader = GenericMediaReader()
    assert reader.can_read(source)
    refs = reader.scan(source)
    assert [ref.external_id for ref in refs] == ["episode_0001"]
    raw = reader.read(refs[0])
    assert {stream.key for stream in raw.streams} == {
        "head.mp4",
        "left.mp4",
        "right.mp4",
    }
    assert raw.metadata["task"]["instruction"] == "pick up the cup"


def test_generic_ingestion_maps_profile_and_checksums(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path)
    manifest = IngestionService().ingest(source, YamlDatasetProfile.load(PROFILE))
    assert manifest.episode_count == 1
    episode = manifest.episodes[0]
    assert episode.task.task_id == "pick"
    assert episode.task.instruction == "pick up the cup"
    assert episode.capability.level == CapabilityLevel.C0_REGISTERED
    assert episode.capability.observed_modalities == [Modality.RGB_VIDEO]
    assert {stream.name for stream in episode.streams} == {
        "camera.head.rgb",
        "camera.left_hand.rgb",
        "camera.right_hand.rgb",
    }
    assert len(episode.provenance.checksums_sha256) == 3
    assert not episode.issues


def test_missing_required_view_is_reported_not_invented(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path, include_right=False)
    manifest = IngestionService().ingest(source, YamlDatasetProfile.load(PROFILE), checksums=False)
    episode = manifest.episodes[0]
    assert {issue.code for issue in episode.issues} == {"PROFILE_REQUIRED_STREAM_MISSING"}
    assert all(stream.source_key != "right.mp4" for stream in episode.streams)


def test_manifest_is_written_atomically(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path)
    service = IngestionService()
    manifest = service.ingest(source, YamlDatasetProfile.load(PROFILE))
    output = tmp_path / "output"
    path = service.write_manifest(manifest, output)
    assert path.is_file()
    assert (output / "episodes" / f"{manifest.episodes[0].episode_id}.json").is_file()
    assert not list(output.rglob("*.tmp"))
