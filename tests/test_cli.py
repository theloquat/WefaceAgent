from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from edca.cli import app
from tests.helpers import generic_fixture

runner = CliRunner()


def test_cli_detect_and_import(tmp_path: Path) -> None:
    source = generic_fixture(tmp_path)
    detected = runner.invoke(app, ["detect", str(source)])
    assert detected.exit_code == 0
    assert "generic_media" in detected.stdout

    output = tmp_path / "manifest"
    imported = runner.invoke(
        app,
        [
            "import",
            str(source),
            "--profile",
            "configs/profiles/generic_multiview.yaml",
            "--output",
            str(output),
        ],
    )
    assert imported.exit_code == 0
    assert "Imported 1 episode" in imported.stdout
    assert (output / "dataset_manifest.json").is_file()

    quality_output = tmp_path / "quality"
    checked = runner.invoke(
        app,
        [
            "qc",
            str(output / "dataset_manifest.json"),
            "--rules",
            "configs/quality_rules.yaml",
            "--output",
            str(quality_output),
        ],
    )
    assert checked.exit_code == 3
    assert "Blocked" in checked.stdout
    assert (quality_output / "quality_summary.json").is_file()

    agent_output = tmp_path / "agent"
    curated = runner.invoke(
        app,
        [
            "curate",
            str(quality_output / "curated_manifest.json"),
            "--provider",
            "replay",
            "--responses",
            "configs/replay_vlm_responses.json",
            "--output",
            str(agent_output),
        ],
    )
    assert curated.exit_code == 0
    assert "QC blocked" in curated.stdout
    assert (agent_output / "agent_summary.json").is_file()
