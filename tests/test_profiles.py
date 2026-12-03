from __future__ import annotations

from pathlib import Path

import pytest

from edca.errors import ProfileError
from edca.ingest import IngestionService
from edca.ingest.profiles import ProfileCatalog, YamlDatasetProfile
from tests.helpers import generic_fixture


def test_profile_catalog_loads_both_builtin_profiles() -> None:
    catalog = ProfileCatalog.from_directory(Path("configs/profiles"))
    assert [profile.profile_id for profile in catalog.list()] == [
        "generic_multiview_demo",
        "lerobot_standard_v3",
    ]


def test_reader_profile_mismatch_is_rejected(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path)
    profile = YamlDatasetProfile.load(Path("configs/profiles/lerobot_standard_v3.yaml"))
    with pytest.raises(ProfileError, match="expects reader"):
        IngestionService().ingest(
            source,
            profile,
            reader_id="generic_media",
            checksums=False,
        )
