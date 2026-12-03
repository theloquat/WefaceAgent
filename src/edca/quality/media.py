"""Full media decode plus inexpensive, explainable visual checks."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from edca.domain import IssueSeverity, StreamDescriptor
from edca.quality.config import MediaRules
from edca.quality.models import (
    CheckStatus,
    Evidence,
    MediaMetrics,
    QualityIssue,
    RuleCheck,
)


@dataclass
class MediaAnalysis:
    metrics: MediaMetrics
    checks: list[RuleCheck]
    issues: list[QualityIssue]


def _fraction(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def probe_media(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe executable is not available")
    command = [
        executable,
        "-v",
        "error",
        "-show_entries",
        (
            "format=format_name,duration:"
            "stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
            "duration,nb_frames"
        ),
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffprobe failed")
    payload = json.loads(completed.stdout)
    video_streams = [
        stream for stream in payload.get("streams", []) if stream.get("codec_type") == "video"
    ]
    if not video_streams:
        raise RuntimeError("container has no video stream")
    stream = video_streams[0]
    format_info = payload.get("format", {})
    return {
        "codec": stream.get("codec_name"),
        "container": format_info.get("format_name"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": _fraction(stream.get("avg_frame_rate")),
        "duration_seconds": _number(stream.get("duration")) or _number(format_info.get("duration")),
        "declared_frame_count": int(stream["nb_frames"])
        if str(stream.get("nb_frames", "")).isdigit()
        else None,
    }


def _laplacian_variance(gray: np.ndarray) -> float:
    pixels = gray.astype(np.float32)
    center = pixels[1:-1, 1:-1]
    laplacian = (
        pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:] - 4 * center
    )
    return float(np.var(laplacian))


def _write_ppm(path: Path, rgb: np.ndarray) -> None:
    """Write dependency-free evidence images that every image viewer can open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = rgb.shape
    with path.open("wb") as handle:
        handle.write(f"P6\n{width} {height}\n255\n".encode())
        handle.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def _issue(
    *,
    code: str,
    stream: StreamDescriptor,
    message: str,
    recommendation: str,
    metric: str,
    value: float | int | str | bool | None,
    threshold: float | int | str | bool | None,
    artifact_uri: str | None = None,
    frame_index: int | None = None,
    timestamp_seconds: float | None = None,
    severity: IssueSeverity = IssueSeverity.ERROR,
) -> QualityIssue:
    return QualityIssue(
        code=code,
        severity=severity,
        message=message,
        stream_name=stream.name,
        recommendation=recommendation,
        evidence=[
            Evidence(
                metric=metric,
                value=value,
                threshold=threshold,
                artifact_uri=artifact_uri,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
            )
        ],
    )


def analyze_media(
    stream: StreamDescriptor,
    rules: MediaRules,
    evidence_dir: Path,
) -> MediaAnalysis:
    path = Path(stream.uri)
    checks: list[RuleCheck] = []
    issues: list[QualityIssue] = []
    if not path.is_file():
        issue = _issue(
            code="MEDIA_FILE_MISSING",
            stream=stream,
            message=f"video file does not exist: {path}",
            recommendation="Re-export the episode or repair the adapter path mapping.",
            metric="exists",
            value=False,
            threshold=True,
            severity=IssueSeverity.BLOCKER,
        )
        return MediaAnalysis(
            metrics=MediaMetrics(
                stream_name=stream.name,
                uri=str(path),
                decoded_frame_count=0,
                sampled_frame_count=0,
            ),
            checks=[RuleCheck(rule_id="media.readable", status=CheckStatus.FAIL)],
            issues=[issue],
        )

    try:
        metadata = probe_media(path)
    except (RuntimeError, json.JSONDecodeError) as exc:
        issue = _issue(
            code="MEDIA_PROBE_FAILED",
            stream=stream,
            message=f"cannot inspect video container: {exc}",
            recommendation="Verify the container, codec and file integrity before re-importing.",
            metric="probe_success",
            value=False,
            threshold=True,
            severity=IssueSeverity.BLOCKER,
        )
        return MediaAnalysis(
            metrics=MediaMetrics(
                stream_name=stream.name,
                uri=str(path),
                decoded_frame_count=0,
                sampled_frame_count=0,
            ),
            checks=[RuleCheck(rule_id="media.readable", status=CheckStatus.FAIL)],
            issues=[issue],
        )

    decoded = 0
    sampled = 0
    black_frames = 0
    overexposed_frames = 0
    blurry_frames = 0
    frozen_pairs = 0
    compared_pairs = 0
    previous_gray: np.ndarray | None = None
    evidence_frames: dict[str, tuple[np.ndarray, int, float | None]] = {}
    decode_error: str | None = None

    try:
        with av.open(str(path)) as container:
            video = container.streams.video[0]
            for frame in container.decode(video):
                frame_index = decoded
                decoded += 1
                if frame_index % rules.sample_stride != 0 or sampled >= rules.max_sampled_frames:
                    continue
                gray = frame.to_ndarray(format="gray")
                rgb = frame.to_ndarray(format="rgb24")
                timestamp = float(frame.time) if frame.time is not None else None
                sampled += 1

                mean_intensity = float(np.mean(gray))
                if mean_intensity <= rules.black_mean_threshold:
                    black_frames += 1
                    evidence_frames.setdefault("black", (rgb, frame_index, timestamp))

                overexposed_pixels = float(np.mean(gray >= rules.overexposed_pixel_threshold))
                if overexposed_pixels >= rules.overexposed_pixel_ratio_per_frame:
                    overexposed_frames += 1
                    evidence_frames.setdefault("overexposed", (rgb, frame_index, timestamp))

                sharpness = _laplacian_variance(gray)
                if sharpness < rules.min_laplacian_variance:
                    blurry_frames += 1
                    evidence_frames.setdefault("blurry", (rgb, frame_index, timestamp))

                if previous_gray is not None:
                    compared_pairs += 1
                    mad = float(
                        np.mean(np.abs(gray.astype(np.float32) - previous_gray.astype(np.float32)))
                    )
                    if mad <= rules.frozen_mad_threshold:
                        frozen_pairs += 1
                        evidence_frames.setdefault("frozen", (rgb, frame_index, timestamp))
                previous_gray = gray
    except (av.error.FFmpegError, OSError, IndexError) as exc:
        decode_error = str(exc)

    def ratio(count: int, denominator: int) -> float:
        return count / denominator if denominator else 0.0

    black_ratio = ratio(black_frames, sampled)
    overexposed_ratio = ratio(overexposed_frames, sampled)
    blurry_ratio = ratio(blurry_frames, sampled)
    frozen_ratio = ratio(frozen_pairs, compared_pairs)

    def evidence_uri(kind: str) -> tuple[str | None, int | None, float | None]:
        if kind not in evidence_frames:
            return None, None, None
        rgb, index, timestamp = evidence_frames[kind]
        target = evidence_dir / stream.name.replace("/", "_") / f"{kind}_{index:06d}.ppm"
        _write_ppm(target, rgb)
        return str(target.resolve()), index, timestamp

    if decode_error or decoded == 0:
        issues.append(
            _issue(
                code="MEDIA_DECODE_FAILED",
                stream=stream,
                message=f"full video decode failed: {decode_error or 'no frames decoded'}",
                recommendation=(
                    "Re-export or transcode the source; do not use the episode downstream."
                ),
                metric="decoded_frame_count",
                value=decoded,
                threshold="> 0 and no decode exception",
                severity=IssueSeverity.BLOCKER,
            )
        )
    duration = metadata["duration_seconds"]
    if duration is None or duration < rules.min_duration_seconds:
        issues.append(
            _issue(
                code="MEDIA_TOO_SHORT",
                stream=stream,
                message="video duration is below the minimum useful duration",
                recommendation="Re-collect the episode or correct the exported time range.",
                metric="duration_seconds",
                value=duration,
                threshold=rules.min_duration_seconds,
            )
        )
    declared = metadata["declared_frame_count"]
    if declared is not None and abs(declared - decoded) > rules.max_decode_frame_delta:
        issues.append(
            _issue(
                code="MEDIA_FRAME_COUNT_MISMATCH",
                stream=stream,
                message="decoded frame count differs from the container declaration",
                recommendation="Inspect for truncation and rebuild the video index before use.",
                metric="absolute_frame_count_delta",
                value=abs(declared - decoded),
                threshold=rules.max_decode_frame_delta,
            )
        )
    metric_specs = [
        (
            "black",
            "MEDIA_BLACK_FRAMES",
            black_ratio,
            rules.max_black_frame_ratio,
            "too many near-black frames",
            "Review the evidence frame and re-collect if the camera was covered or unlit.",
        ),
        (
            "overexposed",
            "MEDIA_OVEREXPOSED",
            overexposed_ratio,
            rules.max_overexposed_frame_ratio,
            "too many overexposed frames",
            "Adjust lighting/exposure and re-collect if task objects are not visible.",
        ),
        (
            "blurry",
            "MEDIA_BLURRY",
            blurry_ratio,
            rules.max_blurry_frame_ratio,
            "too many low-sharpness frames",
            "Review focus and motion blur; tune this dataset-specific threshold if needed.",
        ),
        (
            "frozen",
            "MEDIA_FROZEN_FRAMES",
            frozen_ratio,
            rules.max_frozen_pair_ratio,
            "too many adjacent sampled frames are effectively identical",
            "Inspect capture/upload for freezes; static tasks may require a profile-specific rule.",
        ),
    ]
    for kind, code, value, threshold, message, recommendation in metric_specs:
        if value > threshold:
            artifact, index, timestamp = evidence_uri(kind)
            issues.append(
                _issue(
                    code=code,
                    stream=stream,
                    message=message,
                    recommendation=recommendation,
                    metric=f"{kind}_ratio",
                    value=round(value, 6),
                    threshold=threshold,
                    artifact_uri=artifact,
                    frame_index=index,
                    timestamp_seconds=timestamp,
                )
            )

    checks.append(
        RuleCheck(
            rule_id="media.readable",
            stream_name=stream.name,
            status=(
                CheckStatus.FAIL
                if any(issue.code.startswith("MEDIA_DECODE") for issue in issues)
                else CheckStatus.PASS
            ),
            metrics={"decoded_frame_count": decoded, "decode_error": decode_error},
        )
    )
    checks.append(
        RuleCheck(
            rule_id="media.visual_baseline",
            stream_name=stream.name,
            status=(
                CheckStatus.FAIL
                if any(
                    issue.code
                    in {
                        "MEDIA_BLACK_FRAMES",
                        "MEDIA_OVEREXPOSED",
                        "MEDIA_BLURRY",
                        "MEDIA_FROZEN_FRAMES",
                    }
                    for issue in issues
                )
                else CheckStatus.PASS
            ),
            metrics={
                "black_frame_ratio": round(black_ratio, 6),
                "overexposed_frame_ratio": round(overexposed_ratio, 6),
                "blurry_frame_ratio": round(blurry_ratio, 6),
                "frozen_pair_ratio": round(frozen_ratio, 6),
            },
        )
    )
    return MediaAnalysis(
        metrics=MediaMetrics(
            stream_name=stream.name,
            uri=str(path),
            **metadata,
            decoded_frame_count=decoded,
            sampled_frame_count=sampled,
            black_frame_ratio=black_ratio,
            overexposed_frame_ratio=overexposed_ratio,
            blurry_frame_ratio=blurry_ratio,
            frozen_pair_ratio=frozen_ratio,
        ),
        checks=checks,
        issues=issues,
    )
