from __future__ import annotations

from pathlib import Path

from edca.review import ReviewAction
from edca.workbench import ModelSettings, WorkbenchService
from edca.workbench.web import WorkbenchWebApplication


def _service(tmp_path: Path) -> WorkbenchService:
    return WorkbenchService(
        project_root=Path.cwd(),
        workspace=tmp_path / "workspace",
        inbox=tmp_path / "inbox",
        profiles_directory=Path("configs/profiles"),
        quality_rules=Path("configs/quality_rules.yaml"),
        agent_config=Path("configs/agent.yaml"),
        replay_responses=Path("configs/replay_vlm_responses.json"),
    )


def test_workbench_runs_browser_oriented_batch_to_downloadable_bundle(
    tmp_path: Path,
) -> None:
    service = _service(tmp_path)
    record = service.create_batch(
        name="nontechnical-demo",
        source_id="sample:generic_multiview",
        profile_id="generic_multiview_demo",
    )
    assert record.stage == "draft"
    assert record.preview["video_view_count"] == 3

    service.start_prepare(record.batch_id)
    prepared = service.wait_for_idle(record.batch_id)
    assert prepared.stage == "ready_for_agent"
    assert prepared.summaries["quality"]["passed_count"] == 1

    service.start_agent(record.batch_id, ModelSettings(provider="replay"))
    curated = service.wait_for_idle(record.batch_id)
    assert curated.stage == "awaiting_review"
    assert curated.summaries["agent"]["preannotated_count"] == 1

    queue = service.review_queue(record.batch_id)
    assert len(queue) == 1
    assert len(queue[0]["videos"]) == 3
    preview_video = service.media_path(
        record.batch_id,
        queue[0]["episode_id"],
        "camera.head.rgb",
    )
    assert preview_video.is_file()
    assert "preview_media" in preview_video.parts
    result = service.submit_review(
        record.batch_id,
        queue[0]["episode_id"],
        action=ReviewAction.APPROVE,
        reviewer="browser-user",
        annotation_payload=queue[0]["proposal"],
    )
    assert result["summary"]["approved_count"] == 1
    assert service.get_batch(record.batch_id).stage == "review_complete"

    service.start_export(record.batch_id, "edca_bundle")
    exported = service.wait_for_idle(record.batch_id)
    assert exported.stage == "completed"
    assert exported.exports[-1].eligible
    assert Path(exported.exports[-1].archive_uri or "").is_file()
    service.close()


def test_workbench_web_application_exposes_catalog_and_batch(tmp_path: Path) -> None:
    service = _service(tmp_path)
    application = WorkbenchWebApplication(service)

    status, bootstrap = application.get("/api/bootstrap")
    assert status == 200
    assert any(item["source_id"] == "sample:generic_multiview" for item in bootstrap["sources"])

    status, payload = application.post(
        "/api/batches",
        {
            "name": "web-api-demo",
            "source_id": "sample:generic_multiview",
            "profile_id": "generic_multiview_demo",
        },
    )
    assert status == 201
    batch_id = payload["batch_id"]
    status, loaded = application.get(f"/api/batches/{batch_id}")
    assert status == 200
    assert loaded["preview"]["episode_count"] == 1
    service.close()
