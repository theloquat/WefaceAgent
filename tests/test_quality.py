from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from edca.domain import CapabilityLevel, GateStatus
from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile
from edca.quality import QualityRuleSet, QualityService, evaluate


def _import(source: Path, profile: str, output: Path) -> Path:
    service = IngestionService()
    manifest = service.ingest(source, YamlDatasetProfile.load(Path(profile)))
    return service.write_manifest(manifest, output)


def _rules() -> QualityRuleSet:
    return QualityRuleSet.load(Path("configs/quality_rules.yaml"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_clean_generic_episode_reaches_c1_without_mutating_raw_files(tmp_path: Path) -> None:
    source = tmp_path / "generic"
    shutil.copytree("samples/generic_multiview", source)
    raw_video = source / "episode_0001" / "head.mp4"
    before = _sha256(raw_video)
    manifest_path = _import(
        source,
        "configs/profiles/generic_multiview.yaml",
        tmp_path / "manifest",
    )

    curated, summary = QualityService(_rules()).run(manifest_path, tmp_path / "qc")

    episode = curated.episodes[0]
    assert summary.passed_count == 1
    assert summary.blocked_count == 0
    assert episode.capability.level == CapabilityLevel.C1_QUALITY_CHECKED
    assert episode.capability.gates["quality_checked"] == GateStatus.PASS
    assert episode.quality is not None
    assert Path(episode.quality.report_uri).is_file()
    assert (tmp_path / "qc" / "quality_summary.md").is_file()
    assert _sha256(raw_video) == before


def test_black_video_is_blocked_with_evidence(tmp_path: Path) -> None:
    source = tmp_path / "generic"
    shutil.copytree("samples/generic_multiview", source)
    head = source / "episode_0001" / "head.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=15:d=2",
            "-c:v",
            "mpeg4",
            str(head),
        ],
        check=True,
    )
    manifest_path = _import(
        source,
        "configs/profiles/generic_multiview.yaml",
        tmp_path / "manifest",
    )

    curated, summary = QualityService(_rules()).run(manifest_path, tmp_path / "qc")
    report = json.loads(
        Path(curated.episodes[0].quality.report_uri).read_text(encoding="utf-8")  # type: ignore[union-attr]
    )
    issue_by_code = {issue["code"]: issue for issue in report["issues"]}

    assert summary.blocked_count == 1
    assert curated.episodes[0].capability.level == CapabilityLevel.C0_REGISTERED
    assert "MEDIA_BLACK_FRAMES" in issue_by_code
    evidence = issue_by_code["MEDIA_BLACK_FRAMES"]["evidence"][0]["artifact_uri"]
    assert Path(evidence).is_file()


def test_non_monotonic_timestamp_blocks_lerobot_episode(tmp_path: Path) -> None:
    source = tmp_path / "lerobot"
    shutil.copytree("samples/lerobot_v3", source)
    parquet_path = source / "data" / "chunk-000" / "file-000.parquet"
    rows = pq.read_table(parquet_path).to_pylist()
    rows[12]["timestamp"] = rows[11]["timestamp"]
    pq.write_table(pa.Table.from_pylist(rows), parquet_path)
    manifest_path = _import(
        source,
        "configs/profiles/lerobot_standard_v3.yaml",
        tmp_path / "manifest",
    )

    curated, summary = QualityService(_rules()).run(manifest_path, tmp_path / "qc")

    assert summary.issue_counts_by_code["TIMESTAMP_NOT_MONOTONIC"] == 1
    assert curated.episodes[0].capability.gates["quality_checked"] == GateStatus.BLOCKED


def test_quality_evaluation_computes_issue_code_precision_and_recall(
    tmp_path: Path,
) -> None:
    clean_source = tmp_path / "clean_source"
    bad_source = tmp_path / "bad_source"
    shutil.copytree("samples/lerobot_v3", clean_source)
    shutil.copytree("samples/lerobot_v3", bad_source)
    bad_parquet = bad_source / "data" / "chunk-000" / "file-000.parquet"
    rows = pq.read_table(bad_parquet).to_pylist()
    rows[5]["timestamp"] = rows[4]["timestamp"]
    pq.write_table(pa.Table.from_pylist(rows), bad_parquet)

    clean_manifest = _import(
        clean_source,
        "configs/profiles/lerobot_standard_v3.yaml",
        tmp_path / "clean_manifest",
    )
    bad_manifest = _import(
        bad_source,
        "configs/profiles/lerobot_standard_v3.yaml",
        tmp_path / "bad_manifest",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "cases": [
                    {
                        "case_id": "clean",
                        "manifest": str(clean_manifest),
                        "expected_issue_codes": [],
                    },
                    {
                        "case_id": "bad_timestamp",
                        "manifest": str(bad_manifest),
                        "expected_issue_codes": ["TIMESTAMP_NOT_MONOTONIC"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    result = evaluate(suite, _rules(), tmp_path / "evaluation")

    assert result.precision == 1.0
    assert result.recall == 1.0
