from __future__ import annotations

import json
from pathlib import Path

from edca.agent.models import (
    EpisodeInspection,
    EvidenceBundle,
    EvidenceFrame,
    SemanticAnnotation,
    SemanticProposalEnvelope,
)
from edca.agent.vlm import OllamaVisionClient, VlmRequest


class FakeStructuredRunnable:
    def __init__(self, annotation: dict[str, object], captured: dict[str, object]) -> None:
        self.annotation = annotation
        self.captured = captured

    def invoke(self, messages):
        self.captured["messages"] = messages
        return {
            "raw": None,
            "parsed": SemanticAnnotation.model_validate(self.annotation),
            "parsing_error": None,
        }


class FakeChatModel:
    def __init__(self, annotation: dict[str, object], captured: dict[str, object]) -> None:
        self.annotation = annotation
        self.captured = captured

    def with_structured_output(self, schema, **kwargs):
        self.captured["schema"] = schema
        self.captured["structured_kwargs"] = kwargs
        return FakeStructuredRunnable(self.annotation, self.captured)


def test_ollama_vision_client_sends_images_and_json_schema(
    tmp_path: Path,
) -> None:
    image = tmp_path / "contact.jpg"
    image.write_bytes(b"synthetic-image-bytes")
    annotation = {
        "task_description": "move the cup",
        "objects": ["cup"],
        "outcome": "success",
        "segments": [],
        "anomalies": [],
        "view_assessments": [],
        "overall_confidence": 0.8,
    }
    captured: dict[str, object] = {}

    evidence = EvidenceBundle(
        episode_id="episode",
        sampling_strategy="test",
        frames=[
            EvidenceFrame(
                stream_name="camera.head.rgb",
                timestamp_seconds=0,
                frame_index=0,
                image_uri=str(image),
            )
        ],
        contact_sheets={"camera.head.rgb": str(image)},
    )
    request = VlmRequest(
        episode_id="episode",
        prompt_version="v1",
        source_task="move the cup",
        inspection=EpisodeInspection(
            episode_id="episode",
            capability_level="C1_QUALITY_CHECKED",
            quality_status="pass",
            task_instruction="move the cup",
            duration_seconds=2,
            video_views=["camera.head.rgb"],
            modalities=["rgb_video"],
            has_state=False,
            has_action=False,
            has_timestamp=False,
        ),
        evidence=evidence,
    )

    result = OllamaVisionClient(
        "vision-test",
        chat_model=FakeChatModel(annotation, captured),
    ).generate(request)
    messages = captured["messages"]
    content = messages[0].content

    assert json.loads(result)["annotation"]["task_description"] == "move the cup"
    assert captured["schema"] is SemanticProposalEnvelope
    assert captured["structured_kwargs"] == {
        "method": "json_schema",
        "include_raw": True,
    }
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
