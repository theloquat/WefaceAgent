"""Quality workflow persistence that never mutates raw input data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from edca.domain import DatasetManifest, IssueSeverity, QualityAssessmentRef
from edca.errors import QualityError
from edca.quality.config import QualityRuleSet
from edca.quality.engine import QualityEngine
from edca.quality.models import DatasetQualitySummary, QualityReport, QualityStatus


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_markdown_summary(path: Path, summary: DatasetQualitySummary) -> None:
    issue_rows = (
        "\n".join(
            f"| `{code}` | {count} |"
            for code, count in sorted(summary.issue_counts_by_code.items())
        )
        or "| — | 0 |"
    )
    report_rows = "\n".join(
        f"| `{episode_id}` | `{uri}` |" for episode_id, uri in summary.reports.items()
    )
    content = f"""# Quality summary: {summary.dataset_id}

- Rule set: `{summary.rule_set_id}@{summary.rule_set_version}`
- Episodes: {summary.episode_count}
- Pass: {summary.passed_count}
- Warning: {summary.warning_count}
- Blocked: {summary.blocked_count}

## Findings

| Issue code | Count |
| --- | ---: |
{issue_rows}

## Episode reports

| Episode | Report |
| --- | --- |
{report_rows}

This report describes deterministic baseline checks. It does not prove semantic
correctness, precise sensor synchronization, or policy-training readiness.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


class QualityService:
    def __init__(self, rules: QualityRuleSet) -> None:
        self.rules = rules
        self.engine = QualityEngine(rules)

    def run(
        self,
        manifest_path: Path,
        output: Path,
    ) -> tuple[DatasetManifest, DatasetQualitySummary]:
        manifest_path = manifest_path.expanduser().resolve()
        output = output.expanduser().resolve()
        try:
            manifest = DatasetManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise QualityError(f"cannot load dataset manifest '{manifest_path}': {exc}") from exc

        reports: list[QualityReport] = []
        report_uris: dict[str, str] = {}
        try:
            for episode in manifest.episodes:
                report_path = output / "quality_reports" / f"{episode.episode_id}.json"
                report = self.engine.assess(
                    episode,
                    source_manifest_uri=str(manifest_path),
                    evidence_dir=output / "evidence" / episode.episode_id,
                )
                _write_json(report_path, report.model_dump(mode="json"))
                report_uri = str(report_path.resolve())
                report_uris[episode.episode_id] = report_uri
                self.engine.apply_gate(episode, report, report_uri)
                blockers = sum(
                    issue.severity in {IssueSeverity.ERROR, IssueSeverity.BLOCKER}
                    for issue in report.issues
                )
                episode.quality = QualityAssessmentRef(
                    status=report.status.value,
                    rule_set_id=report.rule_set_id,
                    rule_set_version=report.rule_set_version,
                    report_uri=report_uri,
                    issue_count=len(report.issues),
                    blocker_count=blockers,
                )
                episode.provenance.transformations.append(
                    {
                        "operation": "deterministic_quality_assessment",
                        "rule_set_id": self.rules.rule_set_id,
                        "rule_set_version": self.rules.version,
                        "report_uri": report_uri,
                        "raw_files_modified": False,
                    }
                )
                reports.append(report)

            manifest.manifest_version = "1.0.0"
            counts = Counter(report.status for report in reports)
            issue_counts = Counter(issue.code for report in reports for issue in report.issues)
            summary = DatasetQualitySummary(
                dataset_id=manifest.dataset_id,
                rule_set_id=self.rules.rule_set_id,
                rule_set_version=self.rules.version,
                episode_count=len(reports),
                passed_count=counts[QualityStatus.PASS],
                warning_count=counts[QualityStatus.WARNING],
                blocked_count=counts[QualityStatus.BLOCKED],
                issue_counts_by_code=dict(sorted(issue_counts.items())),
                reports=report_uris,
            )
            _write_json(output / "curated_manifest.json", manifest.model_dump(mode="json"))
            _write_json(output / "quality_summary.json", summary.model_dump(mode="json"))
            _write_markdown_summary(output / "quality_summary.md", summary)
            return manifest, summary
        except OSError as exc:
            raise QualityError(f"cannot write quality output to '{output}': {exc}") from exc
