from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def generic_fixture(root: Path, *, include_right: bool = True) -> Path:
    episode = root / "batch" / "episode_0001"
    episode.mkdir(parents=True)
    (episode / "task.json").write_text(
        json.dumps({"task_id": "pick", "instruction": "pick up the cup"}),
        encoding="utf-8",
    )
    for name in ["head.mp4", "left.mp4"]:
        (episode / name).write_bytes(f"fake-{name}".encode())
    if include_right:
        (episode / "right.mp4").write_bytes(b"fake-right")
    return root / "batch"


def lerobot_fixture(root: Path) -> Path:
    dataset = root / "lerobot"
    info = {
        "codebase_version": "v3.0",
        "repo_id": "tests/lerobot",
        "robot_type": "test_arm",
        "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": ("videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"),
        "features": {
            "observation.images.head": {
                "dtype": "video",
                "shape": [64, 64, 3],
                "fps": 10,
            },
            "observation.state": {"dtype": "float32", "shape": [7], "fps": 10},
            "action": {"dtype": "float32", "shape": [7], "fps": 10},
            "timestamp": {"dtype": "float32", "shape": [1], "fps": 10},
            "episode_index": {"dtype": "int64", "shape": [1], "fps": 10},
        },
    }
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (dataset / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "move the cup"}) + "\n",
        encoding="utf-8",
    )

    row = {
        "episode_index": 0,
        "length": 10,
        "tasks": ["move the cup"],
        "data/chunk_index": 0,
        "data/file_index": 0,
        "dataset_from_index": 0,
        "dataset_to_index": 10,
    }
    metadata_path = dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    metadata_path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([row]), metadata_path)

    data_path = dataset / "data" / "chunk-000" / "file-000.parquet"
    data_path.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": 0,
                    "timestamp": index / 10,
                    "observation.state": [0.0] * 7,
                    "action": [0.1] * 7,
                }
                for index in range(10)
            ]
        ),
        data_path,
    )
    video_path = dataset / "videos" / "observation.images.head" / "chunk-000" / "file-000.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"fake-video")
    return dataset
