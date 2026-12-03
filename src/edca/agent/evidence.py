"""Coarse visual evidence sampling and motion-guided boundary refinement."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from edca.agent.config import SamplingConfig
from edca.agent.models import (
    BoundaryRefinement,
    EvidenceBundle,
    EvidenceFrame,
    SemanticAnnotation,
)
from edca.domain import CanonicalEpisode, Modality, StreamDescriptor
from edca.errors import AgentError


def _safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "._-" else "_" for character in value
    )


def _duration(stream: av.video.stream.VideoStream, container: av.container.InputContainer) -> float:
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return float(container.duration / av.time_base)
    return 0.0


def _target_times(duration: float, count: int) -> list[float]:
    if duration <= 0:
        return [0.0]
    margin = min(0.001, duration / 100)
    return np.linspace(0, max(duration - margin, 0), count).tolist()


def _sample_stream(
    stream: StreamDescriptor,
    output: Path,
    config: SamplingConfig,
) -> list[EvidenceFrame]:
    path = Path(stream.uri)
    if not path.is_file():
        raise AgentError(f"cannot sample missing video '{path}'")
    frames: list[EvidenceFrame] = []
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        targets = _target_times(_duration(video, container), config.frames_per_view)
        target_index = 0
        previous_gray: np.ndarray | None = None
        last_frame: tuple[np.ndarray, float, int, float] | None = None
        for frame_index, frame in enumerate(container.decode(video)):
            timestamp = float(frame.time) if frame.time is not None else 0.0
            gray = frame.to_ndarray(format="gray")
            motion = (
                float(np.mean(np.abs(gray.astype(np.float32) - previous_gray.astype(np.float32))))
                if previous_gray is not None
                else 0.0
            )
            previous_gray = gray
            rgb = frame.to_ndarray(format="rgb24")
            last_frame = (rgb, timestamp, frame_index, motion)
            if target_index >= len(targets) or timestamp + 1e-6 < targets[target_index]:
                continue
            image_path = (
                output / _safe_name(stream.name) / f"coarse_{target_index:02d}_{timestamp:.3f}s.png"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(image_path)
            frames.append(
                EvidenceFrame(
                    stream_name=stream.name,
                    timestamp_seconds=max(timestamp, 0),
                    frame_index=frame_index,
                    image_uri=str(image_path.resolve()),
                    motion_score=max(motion, 0),
                )
            )
            target_index += 1
            if target_index >= len(targets):
                break
        if target_index < len(targets) and last_frame is not None:
            rgb, timestamp, frame_index, motion = last_frame
            image_path = (
                output / _safe_name(stream.name) / f"coarse_{target_index:02d}_{timestamp:.3f}s.png"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(image_path)
            frames.append(
                EvidenceFrame(
                    stream_name=stream.name,
                    timestamp_seconds=max(timestamp, 0),
                    frame_index=frame_index,
                    image_uri=str(image_path.resolve()),
                    motion_score=max(motion, 0),
                )
            )
    if not frames:
        raise AgentError(f"video '{path}' produced no evidence frames")
    return frames


def _sample_stream_at_times(
    stream: StreamDescriptor,
    timestamps: list[float],
    output: Path,
    *,
    prefix: str,
) -> list[EvidenceFrame]:
    """Decode one stream once and retain the first frame at each bounded timestamp."""

    path = Path(stream.uri)
    if not path.is_file():
        raise AgentError(f"cannot sample missing video '{path}'")
    targets = sorted({max(float(value), 0.0) for value in timestamps})
    if not targets:
        raise AgentError("sample_frames requires at least one timestamp")
    frames: list[EvidenceFrame] = []
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        duration = _duration(video, container)
        if duration > 0:
            targets = [min(value, max(duration - 0.001, 0.0)) for value in targets]
        target_index = 0
        previous_gray: np.ndarray | None = None
        last_frame: tuple[np.ndarray, float, int, float] | None = None
        for frame_index, frame in enumerate(container.decode(video)):
            timestamp = max(float(frame.time) if frame.time is not None else 0.0, 0.0)
            gray = frame.to_ndarray(format="gray")
            motion = (
                float(np.mean(np.abs(gray.astype(np.float32) - previous_gray.astype(np.float32))))
                if previous_gray is not None
                else 0.0
            )
            previous_gray = gray
            rgb = frame.to_ndarray(format="rgb24")
            last_frame = (rgb, timestamp, frame_index, motion)
            if timestamp + 1e-6 < targets[target_index]:
                continue
            image_path = (
                output
                / _safe_name(stream.name)
                / f"{_safe_name(prefix)}_{target_index:02d}_{timestamp:.3f}s.png"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(image_path)
            frames.append(
                EvidenceFrame(
                    stream_name=stream.name,
                    timestamp_seconds=timestamp,
                    frame_index=frame_index,
                    image_uri=str(image_path.resolve()),
                    motion_score=max(motion, 0),
                )
            )
            target_index += 1
            if target_index >= len(targets):
                break
        if target_index < len(targets) and last_frame is not None:
            rgb, timestamp, frame_index, motion = last_frame
            image_path = (
                output
                / _safe_name(stream.name)
                / f"{_safe_name(prefix)}_{target_index:02d}_{timestamp:.3f}s.png"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(image_path)
            frames.append(
                EvidenceFrame(
                    stream_name=stream.name,
                    timestamp_seconds=timestamp,
                    frame_index=frame_index,
                    image_uri=str(image_path.resolve()),
                    motion_score=max(motion, 0),
                )
            )
    if not frames:
        raise AgentError(f"video '{path}' produced no adaptive evidence frames")
    return frames


def _contact_sheet(
    stream_name: str,
    frames: list[EvidenceFrame],
    output: Path,
    config: SamplingConfig,
) -> str:
    images = [Image.open(frame.image_uri).convert("RGB") for frame in frames]
    width = config.thumbnail_width
    resized = []
    for image in images:
        height = max(int(image.height * width / image.width), 1)
        resized.append(image.resize((width, height)))
    label_height = 24
    tile_height = max(image.height for image in resized) + label_height
    columns = min(config.contact_sheet_columns, len(resized))
    rows = (len(resized) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * tile_height), color=(24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for index, (image, frame) in enumerate(zip(resized, frames, strict=True)):
        x = (index % columns) * width
        y = (index // columns) * tile_height
        sheet.paste(image, (x, y + label_height))
        draw.text(
            (x + 4, y + 4),
            f"{stream_name}  t={frame.timestamp_seconds:.2f}s",
            fill=(255, 255, 255),
        )
    target = output / f"contact_sheet_{_safe_name(stream_name)}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, quality=88)
    for image in images:
        image.close()
    return str(target.resolve())


def sample_evidence(
    episode: CanonicalEpisode,
    output: Path,
    config: SamplingConfig,
) -> EvidenceBundle:
    video_streams = [
        stream
        for stream in episode.streams
        if stream.modality in {Modality.RGB_VIDEO, Modality.DEPTH_VIDEO}
    ]
    if not video_streams:
        raise AgentError("semantic pre-annotation requires at least one video stream")
    all_frames: list[EvidenceFrame] = []
    contact_sheets: dict[str, str] = {}
    for stream in video_streams:
        frames = _sample_stream(stream, output, config)
        all_frames.extend(frames)
        contact_sheets[stream.name] = _contact_sheet(stream.name, frames, output, config)
    bundle = EvidenceBundle(
        episode_id=episode.episode_id,
        sampling_strategy=(f"uniform_coarse:{config.frames_per_view}_frames_per_view"),
        frames=all_frames,
        contact_sheets=contact_sheets,
    )
    manifest_path = output / "evidence_manifest.json"
    bundle.manifest_uri = str(manifest_path.resolve())
    manifest_path.write_text(
        json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle


def _video_stream(episode: CanonicalEpisode, view_name: str) -> StreamDescriptor:
    stream = next(
        (
            item
            for item in episode.streams
            if item.name == view_name
            and item.modality in {Modality.RGB_VIDEO, Modality.DEPTH_VIDEO}
        ),
        None,
    )
    if stream is None:
        raise AgentError(f"unknown or non-video evidence view '{view_name}'")
    return stream


def sample_frames(
    episode: CanonicalEpisode,
    *,
    view_name: str,
    timestamps_seconds: list[float],
    output: Path,
    config: SamplingConfig,
    evidence_round: int,
    request_id: str,
) -> EvidenceBundle:
    stream = _video_stream(episode, view_name)
    frames = _sample_stream_at_times(
        stream,
        timestamps_seconds,
        output,
        prefix=f"r{evidence_round}_{request_id}",
    )
    sheet = _contact_sheet(
        view_name,
        frames,
        output / f"r{evidence_round}_{_safe_name(request_id)}",
        config,
    )
    bundle = EvidenceBundle(
        episode_id=episode.episode_id,
        sampling_strategy="adaptive_explicit_timestamps",
        frames=frames,
        contact_sheets={view_name: sheet},
        evidence_round=evidence_round,
        request_id=request_id,
    )
    manifest_path = output / f"evidence_manifest_r{evidence_round}_{_safe_name(request_id)}.json"
    bundle.manifest_uri = str(manifest_path.resolve())
    manifest_path.write_text(
        json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return bundle


def sample_window(
    episode: CanonicalEpisode,
    *,
    view_name: str,
    start_seconds: float,
    end_seconds: float,
    fps: float,
    output: Path,
    config: SamplingConfig,
    evidence_round: int,
    request_id: str,
) -> EvidenceBundle:
    if end_seconds <= start_seconds:
        raise AgentError("sample_window end_seconds must be greater than start_seconds")
    step = 1 / fps
    timestamps = np.arange(start_seconds, end_seconds + step / 2, step).tolist()
    bundle = sample_frames(
        episode,
        view_name=view_name,
        timestamps_seconds=timestamps,
        output=output,
        config=config,
        evidence_round=evidence_round,
        request_id=request_id,
    ).model_copy(update={"sampling_strategy": f"adaptive_window:{fps:g}fps"})
    if bundle.manifest_uri:
        Path(bundle.manifest_uri).write_text(
            json.dumps(bundle.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return bundle


def get_motion_peaks(
    episode: CanonicalEpisode,
    *,
    view_name: str,
    top_k: int,
    min_spacing_seconds: float = 0.15,
) -> list[tuple[float, float]]:
    """Return strong, temporally separated frame-difference peaks."""

    stream = _video_stream(episode, view_name)
    ranked = sorted(_motion_series(stream), key=lambda item: item[1], reverse=True)
    selected: list[tuple[float, float]] = []
    for candidate in ranked:
        if all(abs(candidate[0] - current[0]) >= min_spacing_seconds for current in selected):
            selected.append(candidate)
        if len(selected) >= top_k:
            break
    return sorted(selected)


def _motion_series(stream: StreamDescriptor) -> list[tuple[float, float]]:
    values: list[tuple[float, float]] = []
    previous: np.ndarray | None = None
    with av.open(stream.uri) as container:
        video = container.streams.video[0]
        for frame in container.decode(video):
            gray = frame.to_ndarray(format="gray")
            if previous is not None:
                timestamp = float(frame.time) if frame.time is not None else 0.0
                score = float(
                    np.mean(np.abs(gray.astype(np.float32) - previous.astype(np.float32)))
                )
                values.append((max(timestamp, 0), max(score, 0)))
            previous = gray
    return values


def refine_phase_boundaries(
    episode: CanonicalEpisode,
    annotation: SemanticAnnotation,
    config: SamplingConfig,
) -> tuple[SemanticAnnotation, list[BoundaryRefinement]]:
    """Snap continuous internal boundaries only when motion is clearly salient."""
    if len(annotation.segments) < 2:
        return annotation, []
    primary = next(
        (
            stream
            for stream in episode.streams
            if stream.modality == Modality.RGB_VIDEO and stream.role == "head"
        ),
        next(
            (stream for stream in episode.streams if stream.modality == Modality.RGB_VIDEO),
            None,
        ),
    )
    if primary is None:
        return annotation, []
    series = _motion_series(primary)
    if not series:
        return annotation, []
    baseline = float(np.median([score for _, score in series]))
    refined = annotation.model_copy(deep=True)
    results: list[BoundaryRefinement] = []
    for index in range(len(refined.segments) - 1):
        left = refined.segments[index]
        right = refined.segments[index + 1]
        if abs(left.end_seconds - right.start_seconds) > config.boundary_sample_step_seconds:
            continue
        proposed = (left.end_seconds + right.start_seconds) / 2
        candidates = [
            (timestamp, score)
            for timestamp, score in series
            if abs(timestamp - proposed) <= config.boundary_window_seconds
        ]
        if not candidates:
            continue
        timestamp, score = max(candidates, key=lambda item: item[1])
        salient = score >= max(baseline * 1.5, 1.0)
        valid = left.start_seconds < timestamp < right.end_seconds
        applied = salient and valid
        if applied:
            left.end_seconds = timestamp
            right.start_seconds = timestamp
        results.append(
            BoundaryRefinement(
                segment_index=index,
                boundary="end/start",
                proposed_seconds=proposed,
                refined_seconds=timestamp,
                motion_score=score,
                applied=applied,
            )
        )
    return refined, results
