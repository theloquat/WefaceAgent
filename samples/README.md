# Demo data

Run the generator from the repository root:

```bash
.venv/bin/python scripts/generate_demo_data.py --force
```

It creates:

- `generic_multiview/`: three short MP4 files plus `task.json`;
- `lerobot_v3/`: a minimal LeRobot v3-style dataset with Parquet signals, episode metadata and one MP4 shard.

The generated content is synthetic and contains no company, customer or supplier data.

Stage-two anomaly cases are generated separately and are ignored by Git:

```bash
.venv/bin/python scripts/generate_qc_eval_data.py --force
```

They cover clean Generic/LeRobot data plus black video, duration mismatch,
required-view loss and non-monotonic timestamps. The script also writes the
relative-path evaluation suite to `configs/qc_eval_cases.yaml`.

`semantic_eval/` contains small hand-written candidate/golden JSON pairs for
testing metric calculations. They are explicitly marked fixture-only and are
not a claim about VLM performance on real videos.
