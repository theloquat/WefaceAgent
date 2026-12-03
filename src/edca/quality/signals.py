"""Parquet signal completeness and timestamp checks."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from edca.domain import IssueSeverity, Modality, StreamDescriptor
from edca.quality.config import SignalRules
from edca.quality.models import (
    CheckStatus,
    Evidence,
    QualityIssue,
    RuleCheck,
    SignalMetrics,
)


def _issue(
    code: str,
    stream: StreamDescriptor,
    message: str,
    recommendation: str,
    metric: str,
    value: float | int | str | bool | None,
    threshold: float | int | str | bool | None,
    *,
    severity: IssueSeverity = IssueSeverity.ERROR,
) -> QualityIssue:
    return QualityIssue(
        code=code,
        severity=severity,
        message=message,
        stream_name=stream.name,
        recommendation=recommendation,
        evidence=[Evidence(metric=metric, value=value, threshold=threshold)],
    )


def _slice_column(table: pa.Table, stream: StreamDescriptor) -> pa.ChunkedArray:
    start = stream.metadata.get("dataset_from_index")
    end = stream.metadata.get("dataset_to_index")
    if start is None or end is None:
        return table.column(str(stream.metadata["source_column"]))
    start_index = max(int(start), 0)
    length = max(int(end) - start_index, 0)
    return table.slice(start_index, length).column(str(stream.metadata["source_column"]))


def _value_shape(column: pa.ChunkedArray) -> list[int] | None:
    for value in column.to_pylist():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            return [len(value)]
        return []
    return None


def _finite_ratio(column: pa.ChunkedArray) -> float | None:
    finite = 0
    numeric = 0
    for value in column.to_pylist():
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if item is None or isinstance(item, bool):
                continue
            try:
                number = float(item)
            except (TypeError, ValueError):
                continue
            numeric += 1
            finite += int(math.isfinite(number))
    return finite / numeric if numeric else None


def analyze_signals(
    streams: list[StreamDescriptor],
    expected_frame_count: int | None,
    rules: SignalRules,
) -> tuple[list[SignalMetrics], list[RuleCheck], list[QualityIssue]]:
    metrics: list[SignalMetrics] = []
    checks: list[RuleCheck] = []
    issues: list[QualityIssue] = []
    tables: dict[str, pa.Table] = {}
    streams_by_uri: dict[str, list[StreamDescriptor]] = defaultdict(list)
    for stream in streams:
        if stream.storage == "parquet_column":
            streams_by_uri[stream.uri].append(stream)

    for uri, grouped in streams_by_uri.items():
        path = Path(uri)
        if not path.is_file():
            for stream in grouped:
                issues.append(
                    _issue(
                        "SIGNAL_FILE_MISSING",
                        stream,
                        f"Parquet signal file does not exist: {path}",
                        "Re-export the signal shard or repair the adapter path mapping.",
                        "exists",
                        False,
                        True,
                        severity=IssueSeverity.BLOCKER,
                    )
                )
                checks.append(
                    RuleCheck(
                        rule_id="signal.readable",
                        stream_name=stream.name,
                        status=CheckStatus.FAIL,
                    )
                )
            continue
        try:
            tables[uri] = pq.read_table(path)
        except (OSError, pa.ArrowException) as exc:
            for stream in grouped:
                issues.append(
                    _issue(
                        "SIGNAL_READ_FAILED",
                        stream,
                        f"cannot read Parquet signal file: {exc}",
                        "Repair or re-export the Parquet shard.",
                        "read_success",
                        False,
                        True,
                        severity=IssueSeverity.BLOCKER,
                    )
                )
                checks.append(
                    RuleCheck(
                        rule_id="signal.readable",
                        stream_name=stream.name,
                        status=CheckStatus.FAIL,
                    )
                )

    for stream in streams:
        if stream.storage != "parquet_column" or stream.uri not in tables:
            continue
        table = tables[stream.uri]
        column_name = str(stream.metadata.get("source_column", stream.source_key))
        if column_name not in table.column_names:
            issues.append(
                _issue(
                    "SIGNAL_COLUMN_MISSING",
                    stream,
                    f"Parquet column '{column_name}' does not exist",
                    "Correct the profile mapping or export the missing signal.",
                    "column_exists",
                    False,
                    True,
                    severity=IssueSeverity.BLOCKER,
                )
            )
            checks.append(
                RuleCheck(
                    rule_id="signal.readable",
                    stream_name=stream.name,
                    status=CheckStatus.FAIL,
                )
            )
            continue

        column = _slice_column(table, stream)
        row_count = len(column)
        null_ratio = column.null_count / row_count if row_count else 1.0
        finite_ratio = _finite_ratio(column)
        observed_shape = _value_shape(column)
        monotonic: bool | None = None
        if stream.modality == Modality.TIMESTAMP:
            values = [value for value in column.to_pylist() if value is not None]
            try:
                numbers = np.asarray(values, dtype=np.float64)
                monotonic = bool(
                    len(numbers) < 2
                    or np.all(np.isfinite(numbers) & (np.r_[True, np.diff(numbers) > 0]))
                )
            except (TypeError, ValueError):
                monotonic = False

        metrics.append(
            SignalMetrics(
                stream_name=stream.name,
                uri=stream.uri,
                source_column=column_name,
                row_count=row_count,
                null_ratio=null_ratio,
                finite_ratio=finite_ratio,
                strictly_monotonic=monotonic,
                observed_shape=observed_shape,
            )
        )
        stream_issues: list[QualityIssue] = []
        if expected_frame_count is not None:
            delta = abs(row_count - expected_frame_count)
            if delta > rules.max_row_count_delta:
                stream_issues.append(
                    _issue(
                        "SIGNAL_ROW_COUNT_MISMATCH",
                        stream,
                        "signal row count differs from the Episode frame count",
                        "Verify Episode slicing metadata and sensor/video synchronization.",
                        "absolute_row_count_delta",
                        delta,
                        rules.max_row_count_delta,
                    )
                )
        if null_ratio > rules.max_null_ratio:
            stream_issues.append(
                _issue(
                    "SIGNAL_NULL_VALUES",
                    stream,
                    "signal contains too many null values",
                    "Repair missing samples or exclude the affected Episode.",
                    "null_ratio",
                    null_ratio,
                    rules.max_null_ratio,
                )
            )
        if finite_ratio is not None and 1 - finite_ratio > rules.max_non_finite_ratio:
            stream_issues.append(
                _issue(
                    "SIGNAL_NON_FINITE_VALUES",
                    stream,
                    "signal contains NaN or infinite values",
                    "Repair sensor/control values before training export.",
                    "non_finite_ratio",
                    1 - finite_ratio,
                    rules.max_non_finite_ratio,
                )
            )
        if (
            stream.modality == Modality.TIMESTAMP
            and rules.require_strict_timestamp
            and monotonic is not True
        ):
            stream_issues.append(
                _issue(
                    "TIMESTAMP_NOT_MONOTONIC",
                    stream,
                    "timestamps are not strictly increasing",
                    "Correct ordering/duplicates before temporal alignment or training.",
                    "strictly_monotonic",
                    monotonic,
                    True,
                )
            )
        issues.extend(stream_issues)
        checks.append(
            RuleCheck(
                rule_id=(
                    "signal.timestamp_monotonic"
                    if stream.modality == Modality.TIMESTAMP
                    else "signal.completeness"
                ),
                stream_name=stream.name,
                status=CheckStatus.FAIL if stream_issues else CheckStatus.PASS,
                metrics={
                    "row_count": row_count,
                    "null_ratio": null_ratio,
                    "finite_ratio": finite_ratio,
                    "strictly_monotonic": monotonic,
                },
            )
        )
    return metrics, checks, issues
