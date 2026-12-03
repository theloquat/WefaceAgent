"""Create non-confidential QC cases with known, intentionally injected anomalies."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from edca.ingest import IngestionService
from edca.ingest.profiles import YamlDatasetProfile


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def _black_video(path: Path) -> None:
    _run(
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
            "-q:v",
            "4",
            str(path),
        ]
    )


def _short_dynamic_video(path: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:r=15:d=1",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            str(path),
        ]
    )


def _copy(source: Path, target: Path) -> None:
    shutil.copytree(source, target)


def _import(source: Path, profile: Path, output: Path) -> Path:
    service = IngestionService()
    manifest = service.ingest(source, YamlDatasetProfile.load(profile))
    return service.write_manifest(manifest, output)


def _break_timestamp(path: Path) -> None:
    table = pq.read_table(path)
    rows = table.to_pylist()
    rows[12]["timestamp"] = rows[11]["timestamp"]
    pq.write_table(pa.Table.from_pylist(rows), path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("samples/qc_eval"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.exists():
        if not args.force:
            raise SystemExit("QC evaluation data already exists; pass --force to regenerate it")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    generic_source = project_root / "samples" / "generic_multiview"
    lerobot_source = project_root / "samples" / "lerobot_v3"
    generic_profile = project_root / "configs" / "profiles" / "generic_multiview.yaml"
    lerobot_profile = project_root / "configs" / "profiles" / "lerobot_standard_v3.yaml"

    cases: list[dict[str, object]] = []

    clean_generic = output / "clean_generic" / "source"
    _copy(generic_source, clean_generic)
    clean_generic_manifest = _import(
        clean_generic,
        generic_profile,
        output / "clean_generic" / "manifest",
    )
    cases.append(
        {
            "case_id": "clean_generic",
            "manifest": str(clean_generic_manifest),
            "expected_issue_codes": [],
        }
    )

    black = output / "black_head" / "source"
    _copy(generic_source, black)
    _black_video(black / "episode_0001" / "head.mp4")
    black_manifest = _import(black, generic_profile, output / "black_head" / "manifest")
    cases.append(
        {
            "case_id": "black_head",
            "manifest": str(black_manifest),
            "expected_issue_codes": [
                "MEDIA_BLACK_FRAMES",
                "MEDIA_BLURRY",
                "MEDIA_FROZEN_FRAMES",
            ],
        }
    )

    mismatch = output / "duration_mismatch" / "source"
    _copy(generic_source, mismatch)
    _short_dynamic_video(mismatch / "episode_0001" / "right.mp4")
    mismatch_manifest = _import(
        mismatch,
        generic_profile,
        output / "duration_mismatch" / "manifest",
    )
    cases.append(
        {
            "case_id": "duration_mismatch",
            "manifest": str(mismatch_manifest),
            "expected_issue_codes": ["MULTIVIEW_DURATION_MISMATCH"],
        }
    )

    missing = output / "missing_right" / "source"
    _copy(generic_source, missing)
    (missing / "episode_0001" / "right.mp4").unlink()
    missing_manifest = _import(
        missing,
        generic_profile,
        output / "missing_right" / "manifest",
    )
    cases.append(
        {
            "case_id": "missing_right",
            "manifest": str(missing_manifest),
            "expected_issue_codes": ["PROFILE_REQUIRED_STREAM_MISSING"],
        }
    )

    clean_lerobot = output / "clean_lerobot" / "source"
    _copy(lerobot_source, clean_lerobot)
    clean_lerobot_manifest = _import(
        clean_lerobot,
        lerobot_profile,
        output / "clean_lerobot" / "manifest",
    )
    cases.append(
        {
            "case_id": "clean_lerobot",
            "manifest": str(clean_lerobot_manifest),
            "expected_issue_codes": [],
        }
    )

    bad_timestamp = output / "bad_timestamp" / "source"
    _copy(lerobot_source, bad_timestamp)
    _break_timestamp(bad_timestamp / "data" / "chunk-000" / "file-000.parquet")
    bad_timestamp_manifest = _import(
        bad_timestamp,
        lerobot_profile,
        output / "bad_timestamp" / "manifest",
    )
    cases.append(
        {
            "case_id": "bad_timestamp",
            "manifest": str(bad_timestamp_manifest),
            "expected_issue_codes": ["TIMESTAMP_NOT_MONOTONIC"],
        }
    )

    suite_path = project_root / "configs" / "qc_eval_cases.yaml"
    for case in cases:
        case["manifest"] = os.path.relpath(str(case["manifest"]), suite_path.parent)
    suite_path.write_text(
        "# Generated by scripts/generate_qc_eval_data.py\n"
        + yaml.safe_dump({"cases": cases}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    metadata_path = output / "README.json"
    metadata_path.write_text(
        json.dumps(
            {
                "purpose": "Synthetic QC baseline; contains no company or supplier data.",
                "case_count": len(cases),
                "suite": str(suite_path),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(cases)} QC evaluation cases in {output}")


if __name__ == "__main__":
    main()
