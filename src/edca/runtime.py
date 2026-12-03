"""Shared runtime construction for CLI and the internal workbench."""

from __future__ import annotations

from pathlib import Path

from edca.agent import LangChainVisionClient, OllamaVisionClient, ReplayVlmClient


def build_vlm(
    *,
    provider: str,
    responses: Path,
    model: str,
    ollama_url: str,
    model_base_url: str | None,
    structured_output_method: str,
):
    """Build one provider-neutral vision model without exposing credentials.

    API keys remain in the provider's normal environment variable.  The workbench
    persists only non-secret routing settings such as provider, model and base URL.
    """

    if provider == "replay":
        return ReplayVlmClient(responses)
    if provider == "ollama":
        return OllamaVisionClient(model, base_url=ollama_url)
    return LangChainVisionClient.from_provider(
        provider=provider,
        model_id=model,
        base_url=model_base_url,
        structured_output_method=structured_output_method,
    )
