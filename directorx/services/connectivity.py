"""Explicit, minimal checks against configured OpenAI-compatible providers.

Only this module makes network requests, and only when the user invokes a
model-connection test. Never put environment secrets or raw provider messages
in returned diagnostics: credentials can appear in error payloads.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from typing import Any

from directorx.config import AppConfig


def _error_kind(error: BaseException) -> tuple[str, str]:
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(error, "response", None), "status_code", None)
    if isinstance(error, TimeoutError) or type(error).__name__.lower().endswith(
        "timeout"
    ):
        return "timeout", "The service did not answer before the timeout."
    if status in {401, 403}:
        return "auth", "The service rejected the key or does not allow this model."
    if status == 404:
        return (
            "model_or_endpoint",
            "The configured model or API endpoint was not accepted.",
        )
    if status == 429:
        return (
            "rate_or_quota",
            "The service reported a rate limit, user quota or billing limit.",
        )
    if isinstance(status, int) and status >= 500:
        return "provider", "The provider returned a server error; retry later."
    if isinstance(error, (ConnectionError, OSError)) or any(
        value in type(error).__name__.lower() for value in ("connect", "network", "ssl")
    ):
        return "network", "Could not connect securely to the configured endpoint."
    return "provider", "The service returned an unusable completion response."


async def _probe_provider(
    name: str, settings: Any, *, vision: bool, timeout_s: float
) -> dict[str, Any]:
    from openai import AsyncOpenAI

    if not os.environ.get(settings.api_key_env, "").strip():
        return {
            "provider": name,
            "status": "not_run",
            "model": settings.model if vision else settings.screenwriter_model,
            "reason": f"{settings.api_key_env} is not set",
        }
    model = settings.model if vision else settings.screenwriter_model
    client = None
    try:
        # Use the OpenAI-compatible client shared by the configured providers.
        # A single attempt and short output keep the diagnosis cheap and bounded.
        client = AsyncOpenAI(
            api_key=os.environ[settings.api_key_env],
            base_url=settings.base_url.rstrip("/"),
            timeout=timeout_s,
            max_retries=0,
        )
        started = time.monotonic()
        content: Any = "Reply OK."
        if vision:
            image = (
                "data:image/png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
                "/x8AAusB9Y9ZQv0AAAAASUVORK5CYII="
            )
            content = [
                {"type": "text", "text": "Reply OK."},
                {"type": "image_url", "image_url": {"url": image}},
            ]
        completion = await asyncio.wait_for(
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=1,
                temperature=0,
                stream=False,
            ),
            timeout=timeout_s + 0.2,
        )
        if not getattr(completion, "choices", None):
            raise ValueError("Completion has no choices")
        return {
            "provider": name,
            "status": "reachable",
            "model": model,
            "elapsed_s": round(time.monotonic() - started, 2),
            "note": (
                "Minimal text+image request accepted with a synthetic pixel; "
                "no user media was sent."
                if vision
                else "Minimal text request accepted; no storyboard or source "
                "media was sent."
            ),
        }
    except Exception as error:
        kind, reason = _error_kind(error)
        return {
            "provider": name,
            "status": "failed",
            "kind": kind,
            "model": model,
            "reason": reason,
        }
    finally:
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                result = close()
                if asyncio.iscoroutine(result):
                    await result


async def check_connections(
    config: AppConfig, *, timeout_s: float = 15.0
) -> dict[str, Any]:
    """Run both provider probes once; never retried automatically.

    A single explicit click is one diagnostic request per configured provider.
    Timings are informational only; local preflight state is not mutated.
    """
    if not math.isfinite(timeout_s) or not 1.0 <= timeout_s <= 60.0:
        raise ValueError("Connection timeout must be between 1 and 60 seconds")
    results = await asyncio.gather(
        _probe_provider("LLM", config.llm, vision=False, timeout_s=timeout_s),
        _probe_provider("VLM", config.vlm, vision=True, timeout_s=timeout_s),
    )
    ran = sum(item["status"] != "not_run" for item in results)
    return {
        "results": results,
        "attempted": ran,
        "call_count": ran,
        "note": (
            "Only providers with configured keys are contacted, once each; "
            "no automatic retry or user media upload. Even one-token requests "
            "may count against your provider quota."
        ),
    }
