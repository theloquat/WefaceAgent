"""Generate small, non-confidential Generic and LeRobot v3 demo datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def generate_video(path: Path, color: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hue_by_color = {
        "steelblue": "0",
        "seagreen": "60",
        "darkorange": "120",
        "purple": "180",
    }
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x240:r=15:d=2",
        "-vf",
        f"hue=h={hue_by_color.get(color, '0')}",
        "-c:v",
        "mpeg4",
        "-q:v",
        "4",
        str(path),
    ]
    subprocess.run(command, check=True)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def generate_generic(root: Path) -> None:
    episode = root / "generic_multiview" / "episode_0001"
    write_json(
        episode / "task.json",
        {
            "task_id": "organize_cup",
            "instruction": "将桌面上的杯子放入收纳盒",
        },
    )
    generate_video(episode / "head.mp4", "steelblue")
    generate_video(episode / "left.mp4", "seagreen")
    generate_video(episode / "right.mp4", "darkorange")


def generate_lerobot(root: Path) -> None:
    dataset = root / "lerobot_v3"
    info = {
        "codebase_version": "v3.0",
        "repo_id": "edca/demo_lerobot_v3",
        "robot_type": "demo_dual_arm",
        "total_episodes": 1,
        "total_frames": 30,
        "total_tasks": 1,
        "fps": 15,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": ("videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"),
        "features": {
            "observation.images.head": {
                "dtype": "video",
                "shape": [240, 320, 3],
                "fps": 15,
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [7],
                "fps": 15,
            },
            "action": {
                "dtype": "float32",
                "shape": [7],
                "fps": 15,
            },
            "timestamp": {
                "dtype": "float32",
                "shape": [1],
                "fps": 15,
            },
            "episode_index": {"dtype": "int64", "shape": [1], "fps": 15},
            "frame_index": {"dtype": "int64", "shape": [1], "fps": 15},
            "index": {"dtype": "int64", "shape": [1], "fps": 15},
            "task_index": {"dtype": "int64", "shape": [1], "fps": 15},
        },
    }
    write_json(dataset / "meta" / "info.json", info)
    (dataset / "meta").mkdir(parents=True, exist_ok=True)
    (dataset / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "pick up the cup and place it in the bin"}) + "\n",
        encoding="utf-8",
    )

    episode_row = {
        "episode_index": 0,
        "length": 30,
        "tasks": ["pick up the cup and place it in the bin"],
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": 30,
        "meta/episodes/chunk_index": 0,
        "meta/episodes/file_index": 0,
        "videos/observation.images.head/chunk_index": 0,
        "videos/observation.images.head/file_index": 0,
        "videos/observation.images.head/from_timestamp": 0.0,
        "videos/observation.images.head/to_timestamp": 2.0,
    }
    episode_meta = dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    episode_meta.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([episode_row]), episode_meta)

    frame_rows = []
    for index in range(30):
        frame_rows.append(
            {
                "episode_index": 0,
                "frame_index": index,
                "index": index,
                "task_index": 0,
                "timestamp": index / 15.0,
                "observation.state": [index / 100.0] * 7,
                "action": [(index + 1) / 100.0] * 7,
            }
        )
    data_path = dataset / "data" / "chunk-000" / "file-000.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(frame_rows), data_path)

    generate_video(
        dataset / "videos" / "observation.images.head" / "chunk-000" / "file-000.mp4",
        "purple",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("samples"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    generated_targets = [
        output / "generic_multiview",
        output / "lerobot_v3",
    ]
    existing_targets = [target for target in generated_targets if target.exists()]
    if existing_targets:
        if not args.force:
            raise SystemExit("demo data already exists; pass --force to regenerate it")
        for target in existing_targets:
            shutil.rmtree(target)
    output.mkdir(parents=True, exist_ok=True)
    generate_generic(output)
    generate_lerobot(output)
    print(f"Generated demo data in {output}")


if __name__ == "__main__":
    main()
