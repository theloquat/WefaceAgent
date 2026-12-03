"""Evaluate rule findings against intentionally injected anomaly labels."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from edca.errors import QualityError
from edca.quality.config import QualityRuleSet
from edca.quality.models import EvaluationCaseResult, QualityEvaluation
from edca.quality.service import QualityService


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    manifest: str
    expected_issue_codes: list[str]


class EvaluationSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[EvaluationCase]

    @classmethod
    def load(cls, path: Path) -> EvaluationSuite:
        try:
            return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValidationError) as exc:
            raise QualityError(f"cannot load QC evaluation suite '{path}': {exc}") from exc


def evaluate(
    suite_path: Path,
    rules: QualityRuleSet,
    output: Path,
) -> QualityEvaluation:
    suite_path = suite_path.expanduser().resolve()
    suite = EvaluationSuite.load(suite_path)
    base = suite_path.parent
    results: list[EvaluationCaseResult] = []
    total_tp = total_fp = total_fn = 0
    for case in suite.cases:
        manifest_path = Path(case.manifest)
        if not manifest_path.is_absolute():
            manifest_path = (base / manifest_path).resolve()
        _, summary = QualityService(rules).run(
            manifest_path,
            output / "cases" / case.case_id,
        )
        observed = set(summary.issue_counts_by_code)
        expected = set(case.expected_issue_codes)
        tp = sorted(observed & expected)
        fp = sorted(observed - expected)
        fn = sorted(expected - observed)
        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)
        results.append(
            EvaluationCaseResult(
                case_id=case.case_id,
                expected_issue_codes=sorted(expected),
                observed_issue_codes=sorted(observed),
                true_positives=tp,
                false_positives=fp,
                false_negatives=fn,
            )
        )

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 1.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 1.0
    result = QualityEvaluation(
        rule_set_id=rules.rule_set_id,
        rule_set_version=rules.version,
        case_count=len(results),
        precision=precision,
        recall=recall,
        cases=results,
    )
    output.mkdir(parents=True, exist_ok=True)
    target = output / "evaluation.json"
    target.write_text(
        json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result
